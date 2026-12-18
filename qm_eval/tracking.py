"""Portable CPU inference for short vehicle histories.

Only NumPy arrays cross the API boundary. The shared tracking modules use
SciPy's linear_sum_assignment. Inference uses the bundled numeric forests.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from qinmeng_worldmodel import scene_memory as sm
from qinmeng_worldmodel import track_assignment as ta


_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "association.npz"
_WIDTH = 56
_CHUNK = 32


@lru_cache(maxsize=1)
def _forests():
    result = []
    with np.load(_WEIGHTS, allow_pickle=False) as z:
        if int(z["version"]) != 1 or int(z["width"]) != _WIDTH:
            raise ValueError("Unexpected association weights format")
        for name, trees, outputs in (("link", 96, 1), ("speed", 64, 2)):
            f, t, child, value, roots, depth = (
                z[name + "_" + key] for key in
                ("feature", "threshold", "children", "value", "roots", "depth")
            )
            n = len(f)
            if (f.shape != (n,) or t.shape != (n,) or child.shape != (n, 2)
                    or value.shape != (n, outputs) or roots.shape != (trees,)
                    or not 0 < int(depth) <= 32 or np.any((f < 0) | (f >= _WIDTH))
                    or np.any((child < 0) | (child >= n)) or np.any((roots < 0) | (roots >= n))
                    or not np.isfinite(value).all() or not np.isfinite(t).all()):
                raise ValueError("Invalid numeric association tree")
            for a in (f, t, child, value, roots):
                a.setflags(write=False)
            result.append((f, t, child, value, roots, int(depth)))
    return tuple(result)


def _evaluate(x, forest):
    """Vectorized traversal across the trees. Leaf nodes point back to themselves."""
    feature, threshold, children, value, root, depth = forest
    result = np.empty((len(x), value.shape[1]), np.float32)
    for a in range(0, len(x), 1024):
        block = x[a:a + 1024]
        row = np.arange(len(block))[:, None]
        node = root[None, :]
        for _ in range(depth):
            right = (block[row, feature[node]] > threshold[node]).astype(np.int8)
            node = children[node, right]
        result[a:a + len(block)] = value[node].mean(axis=1, dtype=np.float64)
    return result


def _predict(features):
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != _WIDTH or not np.isfinite(x).all():
        raise ValueError("Expected finite association descriptors of width 56")
    return np.concatenate([_evaluate(x, forest) for forest in _forests()], axis=1)


def _velocity_on_fixed_links(objects, time, chains, tracks):
    """Replay the V1 filter along the selected V2 measurements, retaining V2 slot order."""
    out = tracks.astype(np.float32)
    owner, slot = np.nonzero(out[..., 9])
    seq = chains[owner, slot]
    xy = np.zeros((len(seq), 2), float)
    velocity = np.zeros_like(xy)
    residual = np.zeros(len(seq), float)
    age = np.zeros(len(seq), float)
    hits = np.zeros(len(seq), int)
    stamps = time.astype(float)
    for j in range(4):
        seen = seq[:, j] >= 0
        if j:
            live = hits > 0
            dt = stamps[owner, j] - stamps[owner, j-1]
            xy[live] += dt[live, None] * velocity[live]
            age[live] += dt[live]
        matched = seen & (hits > 0)
        if matched.any():
            delta = objects[owner[matched], j, seq[matched, j], :2] - xy[matched]
            gain = np.where(hits[matched] > 1, .38, .70)
            v = velocity[matched] + gain[:, None] * delta / age[matched, None]
            v *= np.minimum(1., 25. / np.linalg.norm(v, axis=1).clip(.1))[:, None]
            velocity[matched] = v
            residual[matched] = .5 * residual[matched] + .5 * np.linalg.norm(delta, axis=1)
        xy[seen] = objects[owner[seen], j, seq[seen, j], :2]
        age[seen] = 0.
        hits[seen] += 1
    missing = seq[:, -1] < 0
    out[owner, slot, sm.VX:sm.VY+1] = velocity
    out[owner, slot, sm.RESID] = residual
    out[owner[missing], slot[missing], :2] = xy[missing]
    return out


def _array(value, shape, name):
    x = np.asarray(value, dtype=np.float32)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite numeric array of shape {shape}")
    return x


def _learned(objects, time, color, edge, ego):
    indices, features = ta.pair_table(objects, time, color, edge, ego)
    pairs = np.zeros((len(objects), 4, 16, 4, 16, 3), np.float32)
    if len(indices):
        pairs[tuple(indices.T)] = _predict(features)
    outputs = [ta.scan(d, t, scores, pose[:, 4:6])
               for d, t, scores, pose in zip(objects, time, pairs, ego, strict=True)]
    states, history = zip(*outputs)
    return np.stack(states), np.stack(history).astype(np.int16)


def track(objects, time, color, edge, ego, camera, corners, version="speed"):
    """Compute the tracking and candidate features for independent four-frame windows.

    Frame order is oldest to current, with all positions in the current rear-axle
    frame (metres forward and left). Provide real relative time in seconds.

    objects[N,4,16,10] = x, y, confidence, COCO class, camera ID, normalized
        box centre u/v, normalized width/height, binary mask. Use zeros for
        absent detections. Camera IDs 0..3 correspond to L0, F0, R0, B0.
    time[N,4] = increasing seconds ending at zero.
    color[N,4,16,24] = BGR histograms, eight bins/channel, joint mass one.
    edge[N,4,16] = visibility/occlusion flags. True denotes uncertainty.
    ego[N,4,7] = body vx, vy, ax, ay and relative x, y, yaw in radians.
    camera[N,4,8,24] = pooled image embeddings, L0 F0 R0 B0 L1 R1 L2 R2.
    corners[N,25,4,4,2] = planned corners at 1, 2, 3, 4 s, each ordered
        front left, front right, rear left, rear right.

    v1 uses geometric tracking. v2 uses learned links and learned velocities.
    speed keeps v2 links and replays v1 velocity updates. No state is shared
    across windows. static/dynamic are features, not safety decisions.
    For v2 and speed, chains[N,16,4] indexes original slots, -1 if missed.
    """
    if version not in ("v1", "v2", "speed"):
        raise ValueError("version must be 'v1', 'v2' or 'speed'")
    objects = np.asarray(objects, dtype=np.float32)
    if objects.ndim != 4:
        raise ValueError("objects must have four dimensions")
    n = len(objects)
    objects = _array(objects, (n, 4, 16, 10), "objects")
    time = _array(time, (n, 4), "time")
    color = _array(color, (n, 4, 16, 24), "color")
    edge = _array(edge, (n, 4, 16), "edge")
    ego = _array(ego, (n, 4, 7), "ego")
    camera = _array(camera, (n, 4, 8, 24), "camera")
    corners = _array(corners, (n, 25, 4, 4, 2), "corners")
    if np.any(np.diff(time, axis=1) <= 0.) or np.any(time[:, -1] != 0.):
        raise ValueError("Each window requires four increasing timestamps ending at zero")
    if not np.isin(edge, [0, 1]).all() or np.any(color < 0.):
        raise ValueError("Expected binary edge flags and nonnegative histograms")
    edge = edge.astype(bool)
    mask = objects[..., 9] == 1.
    measured = objects[mask]
    if (not np.isin(objects[..., 9], [0., 1.]).all()
            or not np.isin(measured[:, 3], [3, 4, 6, 8]).all()
            or not np.isin(measured[:, 4], [0, 1, 2, 3]).all()
            or np.any(measured[:, 7:9] <= 0.) or np.any((measured[:, 2] < 0.) | (measured[:, 2] > 1.))):
        raise ValueError("Invalid detection mask, class, camera, size or probability")
    for frame in objects.reshape(-1, 16, 10):
        live = frame[frame[:, 9] == 1.]
        if len(live) > 1 and len(np.unique(live, axis=0)) != len(live):
            raise ValueError("Duplicate detection rows cannot identify unique source slots")
    scene = np.concatenate((ego, camera.reshape(n, 4, 192)), axis=2)
    past = np.concatenate((scene[:, :3].reshape(n, 597), objects[:, :3].reshape(n, 480), time[:, :3]), axis=1)
    output = dict(tracks=np.empty((n, 16, 16), np.float32),
                  static=np.empty((n, 25, 56), np.float32),
                  dynamic=np.empty((n, 25, 56), np.float32),
                  current=scene[:, -1].copy(), ema=np.empty((n, 199), np.float32), past=past)
    if version != "v1":
        output["chains"] = np.empty((n, 16, 4), np.int16)
    for a in range(0, n, _CHUNK):
        block = slice(a, min(n, a + _CHUNK))
        fixed, legacy = [], []
        for i in range(block.start, block.stop):
            result = None
            for j in range(4):
                result = sm.update(result, objects[i, j], time[i, j], scene[i, j], ego[i, j, 4:6])
            current = sm.update(None, objects[i, -1], time[i, -1], scene[i, -1], ego[i, -1, 4:6])
            fixed.append(current.tracks)
            legacy.append(result.tracks)
            output["ema"][i] = result.ema - scene[i, -1]
        if version == "v1":
            tracks = np.stack(legacy)
        else:
            tracks, chains = _learned(objects[block], time[block], color[block], edge[block], ego[block])
            output["chains"][block] = chains
            if version == "speed":
                tracks = _velocity_on_fixed_links(objects[block], time[block], chains, tracks)
        # Original v1/v2 queries use float64 working states before float32 storage.
        # The fixed-link speed experiment queried a float32 table.
        output["static"][block] = sm.query(np.stack(fixed), corners[block])
        output["dynamic"][block] = sm.query(tracks, corners[block])
        output["tracks"][block] = tracks
    return output
