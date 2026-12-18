"""Camera-local association and simultaneous cross-view ID matching for 2 Hz replay."""
from collections import Counter, deque
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.optimize import linear_sum_assignment

from .vehicle_association import _Track, _color, _image, _pair_metrics


def _array(values, width):
    a = np.asarray(values, dtype=float)
    if a.shape == (0,):
        a = a.reshape(0, width)
    if a.ndim != 2 or a.shape[1] != width or not np.isfinite(a).all():
        raise ValueError(f"Expected finite N by {width} input")
    return a


def appearance_features(bgr, boxes):
    """Extract one normalized central-crop BGR histogram per normalized XYXY box."""
    image = _image(bgr)
    boxes = _boxes(boxes)
    if image.ndim != 3:
        raise ValueError("Expected BGR color exposure")
    return np.array([_color(image, b) for b in boxes]).reshape(-1, 24)


def _boxes(values):
    b = _array(values, 4)
    if (b < 0).any() or (b > 1).any() or (b[:, 2:] <= b[:, :2]).any():
        raise ValueError("Expected normalized XYXY boxes of positive area")
    return b


@dataclass
class _Vehicle:
    image: _Track
    path: deque

    def predict(self, now):
        stamps = np.array([s for s, _ in self.path])
        xy = np.array([p for _, p in self.path])
        dt = (stamps-stamps[-1])/1e6
        dt -= dt.mean()
        velocity = np.clip(dt @ xy/(dt @ dt), -35, 35) if len(dt) > 1 else np.zeros(2)
        return xy[-1] + velocity*((now-stamps[-1])/1e6)


def _margin(values, k):
    rivals = np.delete(values, k)
    return float(rivals.min() - values[k]) if len(rivals) else np.inf


class CameraIdentityTracker:
    """One camera and one trip per instance. Publish immediately in detection order."""

    def __init__(self, use_appearance=True):
        self.use_appearance = use_appearance
        self.live = {}
        self.previous = None
        self.next_id = 0

    def update(self, time_us, boxes, centers_m, colors, previous_to_current):
        """Transform previous ego coordinates to current coordinates with a planar 3×3 pose."""
        now = index(time_us)
        boxes, xy, colors = _boxes(boxes), _array(centers_m, 2), _array(colors, 24)
        pose = np.asarray(previous_to_current, dtype=float)
        if len(boxes) != len(xy) or len(xy) != len(colors):
            raise ValueError("Box, center and appearance counts differ")
        if (colors < 0).any() or not np.allclose(colors.sum(axis=1), 1):
            raise ValueError("Expected normalized color histograms")
        if (pose.shape != (3, 3) or not np.isfinite(pose).all() or
            not np.allclose(pose[2], [0, 0, 1]) or not np.allclose(
                pose[:2, :2].T @ pose[:2, :2], np.eye(2), atol=1e-5) or np.linalg.det(pose[:2,:2]) <= 0):
            raise ValueError("Expected planar rigid motion")
        if self.previous is not None and now <= self.previous:
            raise ValueError("Camera timestamps must strictly increase")
        if self.previous is None or now - self.previous >= 550000:
            self.live.clear()
        self.previous = now
        self.live = {k:t for k,t in self.live.items() if now-t.image.time_us <= 1650000}
        for tr in self.live.values():
            tr.path = deque(((s, pose[:2, :2] @ p + pose[:2, 2]) for s, p in tr.path), maxlen=3)
        matched, statuses = {}, ["new"] * len(xy)
        keys = list(self.live)
        if keys and len(xy):
            tracks = {k:v.image for k,v in self.live.items()}
            iou, shift, size, color, _, _ = _pair_metrics(tracks, {}, boxes, colors, now)
            predicted = np.array([v.predict(now) for v in self.live.values()])
            residual = np.linalg.norm(predicted[:, None]-xy[None], axis=-1)
            allowed = (size < 1.) & (residual <= 10) & ((iou >= .10) | (shift < .85))
            cost = .40*(1-iou) + .20*np.minimum(shift, 2) + .30*np.minimum(residual/6, 2)
            if self.use_appearance:
                allowed &= color < .65
                cost += .30*color
            valid_cost = np.where(allowed, cost, np.inf)
            rr, cc = linear_sum_assignment(np.where(allowed, cost, 1e4))
            for col in np.flatnonzero(allowed.any(axis=0)):
                statuses[col] = "ambiguous"
            for r, c in zip(rr, cc):
                if allowed[r,c] and min(_margin(valid_cost[r], c), _margin(valid_cost[:,c], r)) >= .04:
                    matched[c] = keys[r]
                    statuses[c] = "continued"
        receipts = []
        for j, (b, p, color) in enumerate(zip(boxes, xy, colors, strict=True)):
            k = matched.get(j)
            if k is None:
                k = self.next_id
                self.next_id += 1
                path, velocity = deque(maxlen=3), np.zeros(2)
            else:
                tr = self.live[k]
                path, old = tr.path, tr.image
                shift = (b[:2]+b[2:]-old.box[:2]-old.box[2:])*.5
                velocity = .55*old.velocity + .45*shift/((now-old.time_us)/1e6)
                color = .5*(old.color + color)
            path.append((now, p.copy()))
            self.live[k] = _Vehicle(_Track(b.copy(), velocity, color.copy(), now), path)
            receipts.append(dict(local_id=k, status=statuses[j]))
        return receipts


class SharedVehicleIDs:
    """Join simultaneous local IDs across cameras. Keys are (camera, local_id) pairs."""

    def __init__(self):
        self.previous = None
        self.owners = {}
        self.next_id = 0

    def update(self, time_us, keys, centers_m, colors):
        now = index(time_us)
        xy, colors = _array(centers_m, 2), _array(colors, 24)
        if len(keys) != len(set(keys)) or len(keys) != len(xy) or len(keys) != len(colors):
            raise ValueError("Expected unique synchronized camera-track keys")
        if (colors < 0).any() or not np.allclose(colors.sum(axis=1), 1):
            raise ValueError("Expected normalized color histograms")
        if self.previous is not None and now <= self.previous:
            raise ValueError("Exposure timestamps must strictly increase")
        self.previous = now
        self.owners = {k:v for k,v in self.owners.items() if now-v[1] <= 1650000}
        by_view = {}
        for j, (camera, _) in enumerate(keys):
            by_view.setdefault(camera, []).append(j)
        distance = np.linalg.norm(xy[:,None]-xy[None], axis=-1)
        color = np.abs(colors[:,None]-colors[None]).sum(axis=-1)*.5
        cost = distance/3 + color
        legal = (distance <= 3) & (color <= .36)
        edges = []
        views = list(by_view.values())
        for n, left in enumerate(views):
            for right in views[n+1:]:
                ix = np.ix_(left, right)
                valid = np.where(legal[ix], cost[ix], np.inf)
                for a, b in zip(*np.where(legal[ix])):
                    if min(_margin(valid[a], b), _margin(valid[:,b], a)) >= .12:
                        edges.append((valid[a,b], left[a], right[b]))
        groups = {i: {i} for i in range(len(keys))}
        group_of = list(groups)
        for _, i, j in sorted(edges):
            a, b = group_of[i], group_of[j]
            if a == b:
                continue
            left, right = groups[a], groups[b]
            union = left | right
            if len({keys[t][0] for t in union}) == len(union) and legal[np.ix_(list(left), list(right))].all():
                for t in right:
                    group_of[t] = a
                groups[a] = union
                del groups[b]
        # One old global ID can be retained by only one group in this exposure.
        votes = [Counter(self.owners[keys[t]][0] for t in g if keys[t] in self.owners) for g in groups.values()]
        previous = sorted({k for v in votes for k in v})
        keep = {}
        if previous:
            support = np.array([[v[k] for k in previous] for v in votes])
            for i, j in zip(*linear_sum_assignment(-support)):
                if support[i, j]:
                    keep[i] = previous[j]
        result = [None]*len(keys)
        for i, group in enumerate(groups.values()):
            gid = keep.get(i)
            if gid is None:
                gid, self.next_id = self.next_id, self.next_id+1
            for t in group:
                result[t] = gid
                self.owners[keys[t]] = (gid, now)
        return result
