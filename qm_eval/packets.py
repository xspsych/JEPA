"""Strict, numeric-only interface from frozen upstream features to the memory readouts."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from qinmeng_worldmodel import failure_world as fw
from .tracking import track

CF_CUT = 0.22808361861705823
COMMON = dict(objects=(4, 16, 10), time=(4,), color=(4, 16, 24), edge=(4, 16), ego=(4, 7),
              camera=(4, 8, 24), xy=(25, 41, 4, 2), B8=(128, 112), C8=(128, 112),
              paths=(25, 8, 3), first=(25, 4, 6), wa_risk=(25, 4), student=(25, 4))
OBS = dict(context=(215,), branch=(25, 565), request=(6, 4, 6), history_anchor=())
READY = dict(prior=(128,), now=(25,), future=(25, 6), anchor=())


def validate(d):
    if not isinstance(d, dict) or not isinstance(d.get("paths"), np.ndarray) or not d["paths"].ndim:
        raise ValueError("Expected a dictionary of arrays including paths")
    n = len(d["paths"])
    if not n:
        raise ValueError("Empty packet")
    schema = COMMON | (OBS if "context" in d or "history_anchor" in d else READY)
    if schema.keys() != d.keys():
        raise ValueError(f"Missing {sorted(schema.keys()-d.keys())}, unexpected {sorted(d.keys()-schema.keys())}")
    for k, shape in schema.items():
        v = d[k]
        if not isinstance(v, np.ndarray) or v.shape != (n, *shape):
            raise ValueError(f"Expected {k} shape {(n, *shape)}")
        if v.dtype.kind not in ("biuf" if k == "edge" else "iuf") or not np.isfinite(v).all():
            raise ValueError(f"{k} must contain only finite numeric values")
        if k in ("wa_risk", "student", "now", "future") and ((v < 0) | (v > 1)).any():
            raise ValueError(k + " outside [0, 1]")
        if k.endswith("anchor") and (v.dtype.kind not in "iu" or ((v < 0) | (v >= 25)).any()):
            raise ValueError(k + " must be integer in 0..24")
    return n


@lru_cache(maxsize=2)
def _world(seed):
    path = Path(__file__).resolve().parents[1] / "weights" / f"cf_{seed}.npz"
    with torch.random.fork_rng(devices=[]):
        model = fw.World().float()
    with np.load(path, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def forecast(d):
    """Recompute CF on CPU. Average the two seed probabilities before their product."""
    blocks = []
    for start in range(0, len(d["paths"]), 32):
        context, first, branch, request = (
            torch.tensor(d[k][start:start+32], dtype=torch.float32)
            for k in ("context", "first", "branch", "request"))
        priors, now, tail = [], [], []
        for seed in fw.SEEDS:
            model = _world(seed)
            priors.append(model.initial(context).numpy())
            end, logits, _ = model.reach(context, first, branch)
            now.append(logits.sigmoid().numpy()[..., 0])
            tail.append(model.extend(end, request).sigmoid().numpy()[..., 0])
        blocks.append((np.concatenate(priors, 1), np.mean(now, 0), np.mean(tail, 0)))
    prior, value, future = (np.concatenate(x) for x in zip(*blocks, strict=True))
    value, future = value.astype(float), future.astype(float)
    risk = np.maximum(d["wa_risk"], d["student"])
    prop = fw.propose(d["paths"].astype(float), fw.backup(value, future, "cf"), risk)
    anchor = np.where(d["history_anchor"] != 0, d["history_anchor"], prop.select(CF_CUT))
    return dict(prior=prior, now=value, future=future, anchor=anchor)


def roads(d):
    """Sample SDF at all 41 planned poses. Reject the entire window if any corner leaves the domain."""
    xy = d["xy"]
    n = len(xy)
    result = {k: np.empty((n, 25, 28), np.float32) for k in ("B8", "C8")}
    complete = np.empty(n, bool)
    for start in range(0, n, 32):
        sl = slice(start, start+32)
        idx = (xy[sl].astype(float) - (-4., -24.)) / .5
        hi = np.array([127, 111])
        ok = ((idx >= 0.) & (idx <= hi)).all((1, 2, 3, 4))
        complete[sl] = ok
        idx[~ok] = 0
        low = np.minimum(np.floor(idx).astype(np.int32), hi-1)
        i, j = low[..., 0], low[..., 1]
        dx, dy = (idx-low)[..., 0], (idx-low)[..., 1]
        r = np.arange(len(idx))[:, None, None, None]
        for key, out in result.items():
            g = d[key][sl]
            dist = ((1-dx)*((1-dy)*g[r, i, j] + dy*g[r, i, j+1])
                    + dx*((1-dy)*g[r, i+1, j] + dy*g[r, i+1, j+1])).astype(np.float32)
            dist[~ok] = 0
            seg = dist[:, :, 1:].min(-1).reshape(len(idx), 25, 4, 10)
            out[sl] = np.concatenate([dist[:, :, 0], dist[:, :, 1:].min(2), dist[:, :, -1],
                seg.min(3), seg.mean(3), (seg < .20).mean(3), np.maximum(.20-seg, 0).mean(3)], 2)
    return dict(complete=complete, **result)


def prepare(packet, version="speed"):
    n = validate(packet)
    base = forecast(packet) if "context" in packet else {k: packet[k] for k in READY}
    obs = track(*(packet[k] for k in ("objects", "time", "color", "edge", "ego", "camera")),
                packet["xy"][:, :, 10::10], version=version)
    features = {k: obs[k] for k in ("static", "dynamic", "current", "ema", "past")}
    control = np.concatenate([packet[k].reshape(n, 25, 24) for k in ("paths", "first")], 2)
    return dict(**base, **features, **roads(packet), action=control.astype(np.float32),
                **{k: packet[k] for k in ("paths", "student", "wa_risk")})
