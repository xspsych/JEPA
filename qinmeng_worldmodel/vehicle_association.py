"""Streaming vehicle IDs for a single front camera. Install the optional vision dependencies."""

from dataclasses import dataclass
from operator import index

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _color(image, box):
    h, w = image.shape[:2]
    lo, hi = box[:2], box[2:]
    pad = .15 * (hi - lo)
    x, y = np.minimum(((lo + pad) * [w, h]).astype(int), [w-1, h-1])
    r, b = ((hi - pad) * [w, h]).astype(int)
    patch = image[y:max(y+1, b), x:max(x+1, r)]
    samples = patch[::max(1, patch.shape[0]//12), ::max(1, patch.shape[1]//12)].reshape(-1, 3)
    return np.concatenate([np.bincount(samples[:, k]//32, minlength=8) for k in range(3)]) / (3*len(samples))


def _image(image):
    a = np.asarray(image)
    if a.dtype != np.uint8 or a.ndim not in (2, 3) or min(a.shape[:2]) < 1 or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError("Expected a nonempty uint8 grayscale or BGR image")
    return a


def _gray(image):
    h, w = image.shape[:2]
    if max(h, w) > 480:
        scale = 480 / max(h, w)
        image = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


class _Flow:
    """Carry the original corners, their current positions and their owning boxes across frames."""

    def __init__(self, gray, boxes):
        h, w = gray.shape
        points, owners = [], []
        for j, box in enumerate(boxes):
            lo, hi = box[:2], box[2:]
            pad = .15 * (hi - lo)
            x, y = np.floor((lo+pad)*[w,h]).astype(int)
            r, b = np.ceil((hi-pad)*[w,h]).astype(int)
            if r-x < 5 or b-y < 5:
                continue
            local = cv2.goodFeaturesToTrack(gray[y:b,x:r], 18, .015, 2)
            if local is not None and len(local) >= 4:
                points.extend(local[:,0] + [x,y])
                owners.extend([j]*len(local))
        self.current = np.asarray(points, np.float32).reshape(-1,1,2)
        self.start = self.current.copy()
        self.owner = np.array(owners, dtype=int)
        self.image = gray
        self.boxes = boxes

    def advance(self, gray):
        if len(self.current) >= 4:
            opts = dict(winSize=(15,15), maxLevel=3)
            q, ok, _ = cv2.calcOpticalFlowPyrLK(self.image, gray, self.current, None, **opts)
            back, inv, _ = cv2.calcOpticalFlowPyrLK(gray, self.image, q, None, **opts)
            h, w = gray.shape
            active = (ok[:,0]>0) & (inv[:,0]>0) & (np.linalg.norm(back[:,0]-self.current[:,0], axis=1)<=1)
            active &= ((q[:,0]>=0) & (q[:,0]<[w,h])).all(axis=1)
            self.current, self.start, self.owner = q[active], self.start[active], self.owner[active]
        self.image = gray

    def hints(self, ids):
        h, w = self.image.shape
        displacement = (self.current-self.start)[:,0]
        hints = {}
        for j in np.unique(self.owner):
            points = displacement[self.owner==j]
            if len(points) < 4:
                continue
            residual = np.linalg.norm(points-np.median(points,axis=0), axis=1)
            good = residual <= max(1.5, 2*np.median(residual))
            if good.sum() >= 4:
                delta = np.median(points[good],axis=0)/[w,h]
                hints[ids[j]] = self.boxes[j] + np.tile(delta,2)
        return hints


@dataclass
class _Track:
    box: np.ndarray
    velocity: np.ndarray
    color: np.ndarray
    time_us: int

    def predict(self, time_us):
        delta = np.clip(self.velocity*(time_us/1e6-self.time_us/1e6), -.16, .16)
        return self.box + np.tile(delta,2)


def _pair_metrics(tracks, hints, boxes, colors, time_us):
    predicted = np.array([hints[k] if k in hints else track.predict(time_us) for k,track in tracks.items()])
    a, b = predicted[:,None,:], boxes[None,:,:]
    inter = np.maximum(0, np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(axis=2)
    a_size, b_size = a[:,:,2:]-a[:,:,:2], b[:,:,2:]-b[:,:,:2]
    iou = inter/np.maximum(1e-9, a_size.prod(axis=2)+b_size.prod(axis=2)-inter)
    widths = np.maximum(a_size,.025)
    center_delta = (a[:,:,:2]+a[:,:,2:]) - (b[:,:,:2]+b[:,:,2:])
    distance = np.linalg.norm(center_delta/(2*widths),axis=2)
    size = np.abs(np.log(np.maximum(b_size,.025)/widths)).max(axis=2)
    color = np.abs(np.stack([t.color for t in tracks.values()])[:,None]-colors[None]).sum(axis=2)/2
    allowed = (size<.85) & (color<.65) & ((iou>=.16) | ((distance<.55) & (color<.33)))
    cost = .55*(1-iou) + .22*np.minimum(distance,2) + .23*color
    return iou, distance, size, color, allowed, cost


def _match(tracks, hints, boxes, colors, time_us):
    if not tracks or not len(boxes):
        return {}
    keys = list(tracks)
    *_, allowed, cost = _pair_metrics(tracks,hints,boxes,colors,time_us)
    rr, cc = linear_sum_assignment(np.where(allowed,cost,1e4))
    return {int(c):keys[r] for r,c in zip(rr,cc) if allowed[r,c]}


class VehicleAssociation:
    """One camera per instance. Times are increasing integer microseconds.

    Pass frames in exposure order. Use detection_due() to schedule a detector at 2 Hz.
    update() returns IDs in box order, [] for an empty detection, or None between detections.
    """

    def __init__(self, source_hz=10, association_hz=10):
        self.source_hz = index(source_hz)
        self.association_hz = index(association_hz)
        if self.association_hz not in (8,10) or self.source_hz not in (10,20):
            raise ValueError("Use a 10 or 20 Hz camera and 8 or 10 Hz association")
        self._latest = self._anchor = None
        self._flow = None
        self._tracks = {}
        self._last_ids = []
        self._next_id = 0
        self._step = 1
        self.flow_steps = 0

    def _tick(self, time_us):
        return ((time_us-self._anchor)*self.source_hz + 500_000)//1_000_000

    def _source_tick_for_step(self, step):
        return (2*step*self.source_hz+self.association_hz)//(2*self.association_hz)

    def detection_due(self, time_us):
        time_us = index(time_us)
        return self._anchor is None or self._tick(time_us) >= self._source_tick_for_step(self.association_hz//2)

    def update(self, time_us, image, boxes=None, *, appearance_frame=None):
        """Accept a gray/BGR frame and optional normalized XYXY vehicle boxes.

        BGR supplies vehicle appearance. With preprocessed gray imagery, pass the
        corresponding BGR exposure as appearance_frame when nonempty boxes arrive.
        """
        time_us = index(time_us)
        if self._latest is not None and time_us <= self._latest:
            raise ValueError("Camera timestamps must strictly increase")
        image = _image(image)
        if boxes is not None:
            boxes = np.array(boxes, dtype=float, copy=True)
            if boxes.shape == (0,):
                boxes = boxes.reshape(0,4)
            if (boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
                    or (boxes<0).any() or (boxes>1).any() or (boxes[:,2:]<=boxes[:,:2]).any()):
                raise ValueError("Expected normalized XYXY boxes with positive area")
            bgr = image if appearance_frame is None else _image(appearance_frame)
            if len(boxes) and bgr.ndim != 3:
                raise ValueError("Nonempty detections require a BGR appearance frame")
            colors = np.array([_color(bgr,b) for b in boxes]).reshape(-1,24)

        if self._latest is not None and (2*(time_us-self._latest)*self.source_hz > 3_000_000
                                         or self._anchor is not None and time_us-self._anchor > 1_100_000):
            self._flow = None
        self._latest = time_us
        if self._flow is None and boxes is None:
            return None
        if boxes is None and self._tick(time_us) < self._source_tick_for_step(self._step):
            return None
        gray = _gray(image)
        hints = {}
        if self._flow is not None and gray.shape == self._flow.image.shape:
            self._flow.advance(gray)
            self.flow_steps += 1
            while self._source_tick_for_step(self._step) <= self._tick(time_us):
                self._step += 1
            if boxes is not None:
                hints = self._flow.hints(self._last_ids)
        else:
            self._flow = None
        if boxes is None:
            return None
        self._tracks = {k:t for k,t in self._tracks.items() if time_us-t.time_us <= 1_100_000}
        matched = _match(self._tracks,hints,boxes,colors,time_us)
        ids = []
        for j,(box,color) in enumerate(zip(boxes,colors,strict=True)):
            if j in matched:
                num = matched[j]
                old = self._tracks[num]
                shift = (box[:2]+box[2:])*.5 - (old.box[:2]+old.box[2:])*.5
                velocity = .55*old.velocity + .45*shift/(time_us/1e6-old.time_us/1e6)
                color = .5*old.color + .5*color
            else:
                num = self._next_id
                self._next_id += 1
                velocity = np.zeros(2)
            self._tracks[num] = _Track(box,velocity,color,time_us)
            ids.append(num)
        self._flow = _Flow(gray,boxes)
        self._anchor, self._step, self._last_ids = time_us, 1, ids.copy()
        return ids
