"""Camera-only short tracks, per-actor state and conditional clearance rollouts."""
import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_ACTORS = 12
HORIZONS = (1, 2, 4, 8)
KINDS = (3, 4, 6, 8)


def centers(d):
    """Approximate the center from the observed face and the ego origin at exposure."""
    xy = d["xy"].astype(float)
    direction = xy
    if "poses" in d:
        origins = np.repeat(d["poses"][:, :, :2].reshape(-1, 2), np.diff(d["offsets"], axis=1).ravel(), axis=0)
        direction = xy - origins
    ray = direction / np.linalg.norm(direction, axis=1, keepdims=True).clip(.1)
    length = np.where(d["kind"] == 4, .6, np.where(d["kind"] >= 6, 2., 1.45))
    return xy + ray * np.where(d["edge"], 0., length)[:, None]


def link(d, pos, window):
    """Associate backwards inside this packet. Each observation can serve at most one track."""
    offsets = d["offsets"][window]
    stamps = np.array([-.5, -1., -1.5])
    ids = np.arange(offsets[3], offsets[4], dtype=int)
    keep = []
    for i in ids[np.argsort(-d["score"][ids], kind="stable")]:
        if np.linalg.norm(pos[i]) > 65.:
            continue
        if any(d["cam"][i] != d["cam"][j] and np.linalg.norm(pos[i] - pos[j]) < 2. for j in keep):
            continue
        keep.append(i)
    # Distance ranking only. No future path or target vehicle IDs enter association.
    keep = sorted(keep, key=lambda i: np.linalg.norm(pos[i]) / (.55 + d["score"][i]))[:MAX_ACTORS]
    tab = np.full((len(keep), 4), -1, dtype=int)
    if not keep:
        return tab
    tab[:, -1] = keep
    now = tab[:, -1]
    vel = np.zeros((len(now), 2))
    count = np.zeros(len(now))
    box = d["box"]
    for step, dt in zip((2, 1, 0), stamps, strict=True):
        past = np.arange(offsets[step], offsets[step + 1], dtype=int)
        if not len(past):
            continue
        a = now[:, None]
        b = past[None, :]
        pred = pos[now] + dt * vel
        err = np.linalg.norm(pred[:, None] - pos[b], axis=-1)
        distance = np.linalg.norm(pos[now], axis=-1)
        base = np.where(count > 0, 3. + 1.8 * abs(dt), 2. + 12. * abs(dt))
        radius = (base + .075 * distance)[:, None]
        color = np.linalg.norm(d["color"][a] - d["color"][b], axis=-1)
        scale = (box[a, 3]-box[a, 1]) / (box[b, 3]-box[b, 1]).clip(.002)
        size = np.abs(np.log(scale.clip(.01, 100.)))
        cost = (err / radius + .45 * color + .25 * size +
                .20 * (d["cam"][a] != d["cam"][b]) + .20 * (d["kind"][a] != d["kind"][b]))
        allowed = (err < radius) & (cost < 1.45) & (size < 1.4)
        i, j = linear_sum_assignment(np.where(allowed, cost, 1.e5))
        ok = allowed[i, j]
        i, j = i[ok], j[ok]
        tab[i, step] = past[j]
        slope = (pos[past[j]] - pos[now[i]]) / dt
        vel[i] = (.25 * vel[i] * count[i, None] + slope) / (1. + .25 * count[i, None])
        count[i] += 1
    return tab


def packet(d, pos, j):
    """Return rows with actor-local history and a finite summary of nearby traffic."""
    ids = link(d, pos, j)
    k = ids[:, -1]
    seen = ids >= 0
    # Input packet is the 2 Hz history exposed to the planner.
    times = np.array([-1.5, -1., -.5, 0.])
    dt = times - (times * seen).sum(1, keepdims=True) / seen.sum(1, keepdims=True)
    xy = pos[np.where(seen, ids, k[:, None])]
    slope = (dt[:, :, None] * seen[:, :, None] * (xy - xy[:, -1:])).sum(1)
    v = slope / (dt**2 * seen).sum(1, keepdims=True).clip(.01)
    speed = np.linalg.norm(v, axis=1)  # raw speed is also an outlier cue
    v *= np.minimum(1., 24. / speed.clip(.1))[:, None]
    errors = xy - xy[:, -1:] - times[None, :, None] * v[:, None]
    jitter = (np.linalg.norm(errors, axis=-1) * seen).sum(1) / seen.sum(1)
    box = d["box"][k]
    center = pos[k]
    pair = center[:, None] - center[None]
    dist = np.linalg.norm(pair, axis=2)
    np.fill_diagonal(dist, np.inf)
    nearest = np.argmin(dist, axis=1) if len(k) else np.zeros(0, int)
    close = np.min(dist, axis=1, initial=50.)
    vel_near = np.where((close < 20.)[:, None], v[nearest], 0.)
    kind = d["kind"][k]
    shape = box[:, 2:] - box[:, :2]
    lo = (d["score"][np.where(seen, ids, k[:, None])] * seen).sum(1) / seen.sum(1)
    x = np.column_stack((center, v, seen.sum(1), jitter, kind, d["score"][k], d["edge"][k],
                         np.linalg.norm(center, axis=1), speed, shape, box, lo, seen[:, :3],
                         np.eye(4)[d["cam"][k].astype(int)], kind[:, None] == np.asarray(KINDS),
                         (xy[:, :-1] - center[:, None]).reshape(len(k), 6),
                         close, vel_near, (dist < 12.).sum(1), (dist < 25.).sum(1)))
    return k, x


def coordinates(paths, successors):
    """Transform predicted local successors to the present ego frame for every first action."""
    if paths.shape[1:] != (25, 8, 3) or successors.shape != (len(paths), 6, 8, 3):
        raise ValueError("Expected 25 prefixes and 6 vehicle-frame continuations")
    if not np.isfinite(paths).all() or not np.isfinite(successors).all():
        raise ValueError("Nonfinite path")
    start = paths[:, :, -1, None, None]
    c, s = np.cos(start[..., 2]), np.sin(start[..., 2])
    x, y, yaw = np.moveaxis(successors[:, None], -1, 0)
    offset = np.stack([c*x-s*y, s*x+c*y, yaw + np.zeros_like(c)], axis=-1)
    return start + offset


def responses(xy, ego, previous, delay, follow):
    """One lagged following scenario. Keep a nonresponsive branch as a control.

    xy has shape B x agents x 2, ego has shape B x actions x 3.
    delay is the accumulated XY offset lost relative to the unperturbed actor.
    """
    delta = xy - previous
    step = np.linalg.norm(delta, axis=-1)
    direction = delta / step[..., None].clip(.01)
    u, v = direction[:, None, :, 0], direction[:, None, :, 1]
    dx = ego[:, :, None, 0] - previous[:, None, :, 0] + delay[..., 0]
    dy = ego[:, :, None, 1] - previous[:, None, :, 1] + delay[..., 1]
    forward, across = dx*u + dy*v, dy*u - dx*v
    aligned = (u*np.cos(ego[:, :, None, 2]) + v*np.sin(ego[:, :, None, 2])) > .7
    in_lane = (forward > 0.) & (np.abs(across) < 2.1) & aligned & (step[:, None] > .45)
    demand = np.clip((4.5 + 2.4*step[:, None] - forward)/8., 0., 1.) * in_lane
    # Position lags by no more than one half-second displacement per step.
    follow = np.minimum(.75 * follow + .5 * demand, step[:, None])
    follow = np.minimum(follow, (10. - np.linalg.norm(delay, axis=-1)).clip(0.))
    delay = delay + follow[..., None] * direction[:, None]
    return xy[:, None] - delay, delay, follow
