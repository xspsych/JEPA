"""Offline memory readouts and constrained candidate selection for precomputed inputs.

Inputs are raw numeric arrays, before normalization. Use the feature generator that
matches the requested version. This module never loads a pickle or a Torch checkpoint.

FP32 is the portable default. The original inference used CUDA bfloat16 autocast
for the readouts, followed by float32 probabilities and a float64 ensemble mean.
Use device="cuda", bf16=True and the original batch boundaries for closest replay.
Rounding can change calibrated risks, eligibility and threshold decisions on any
other device or precision. No bitwise equivalence across platforms is assumed.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from qinmeng_worldmodel import memory_world as mw, road_transition as rt


WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "heads"
VERSIONS = ("v1", "v2", "speed")
ARMS = ("B8_static", "C8_static", "B8_memory", "C8_memory", "B8_history", "C8_history")
TASKS, SIZES, SEEDS = mw.TASKS, mw.SIZES, mw.SEEDS
FEATURE_SHAPES = dict(prior=(128,), current=(199,), ema=(199,), past=(1080,),
                      action=(25, 48), static=(25, 56), dynamic=(25, 56), B8=(25, 28), C8=(25, 28))
INPUT_SHAPES = dict(**FEATURE_SHAPES, paths=(25, 8, 3), wa_risk=(25, 4), student=(25, 4),
                    now=(25,), future=(25, 6), anchor=(), complete=())
SCENE_WIDTH = sum(FEATURE_SHAPES[k][-1] for k in mw.FIELDS[:4])


def _archive(name):
    manifest = json.loads((WEIGHTS / "manifest.json").read_bytes())
    if manifest["format"] != 1 or manifest["seeds"] != list(SEEDS):
        raise ValueError("Unsupported weight format or seed order")
    blob = (WEIGHTS / name).read_bytes()
    if sha256(blob).hexdigest() != manifest["sha256"][name]:
        raise ValueError(f"Weight integrity check failed for {name}")
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if any(v.dtype.kind != "f" or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError(f"Invalid numeric weights in {name}")
    return arrays


@lru_cache(maxsize=3)
def _normalization(version):
    params = _archive(f"{version}_norm.npz")
    if len(params) != 2 * len(FEATURE_SHAPES):
        raise ValueError("Unexpected normalization fields")
    for k, shape in FEATURE_SHAPES.items():
        mean, std = params[k + "_mean"], params[k + "_std"]
        if mean.shape != (shape[-1],) or std.shape != mean.shape or np.any(std <= 0):
            raise ValueError(f"Invalid normalization for {k}")
    return params


@lru_cache(maxsize=16)
def _networks(stem, device):
    arrays = _archive(stem + ".npz")
    curve = {k: arrays.pop("curve_" + k) for k in ("x", "y")}
    x, y = curve["x"], curve["y"]
    cut = arrays.pop("cut").item()
    if (cut < 0 or x.ndim != 1 or not len(x) or y.shape != x.shape
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) < 0)
            or min(x[0], y[0]) < 0 or max(x[-1], y[-1]) > 1):
        raise ValueError("Invalid calibration knots or threshold")
    models = []
    # Protect the host application's random state while instantiating the networks.
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            model = mw.Readout(SCENE_WIDTH).float()
            state = {k: torch.from_numpy(arrays.pop(f"s{seed}.{k}")) for k in model.state_dict()}
            model.load_state_dict(state, strict=True)
            models.append(model.eval().requires_grad_(False).to(device))
    if arrays:
        raise ValueError("Unexpected model fields")
    return models, curve, cut


def _validate(batch):
    if not isinstance(batch, dict) or batch.keys() != INPUT_SHAPES.keys():
        raise ValueError(f"Expected exactly these batch keys: {tuple(INPUT_SHAPES)}")
    mask = batch["complete"]
    if not isinstance(mask, np.ndarray) or mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("complete must be a 1-D Boolean array")
    n = len(mask)
    for k, shape in INPUT_SHAPES.items():
        v = batch[k]
        if not isinstance(v, np.ndarray) or v.shape != (n, *shape):
            raise ValueError(f"{k} must be a NumPy array of shape {(n, *shape)}")
        if k == "complete":
            continue
        if k == "anchor":
            if v.dtype.kind not in "iu" or np.any((v < 0) | (v >= 25)):
                raise ValueError("anchor must contain integer action IDs from 0 to 24")
            continue
        if v.dtype.kind not in "iuf" or not np.isfinite(v[mask]).all():
            raise ValueError(f"{k} must be numeric and finite on complete windows")
        if k in ("wa_risk", "student", "now", "future"):
            if np.any((v[mask] < 0) | (v[mask] > 1)):
                raise ValueError(f"{k} must lie in [0, 1]")
    plans = batch["paths"][mask].reshape(int(mask.sum()), 25, 24)
    if not np.array_equal(batch["action"][mask, :, :24].astype(np.float32), plans.astype(np.float32)):
        raise ValueError("The first 24 action features must match flattened paths, in candidate order")
    return mask


@torch.inference_mode()
def predict(batch: dict, version="speed", arm="C8_memory", device="cpu", *, bf16=False):
    """Return one action per window and estimates for all 25 candidates.

    INPUT_SHAPES gives trailing dimensions. Each row uses one version's raw cache.
    The six probability blocks follow TASKS and SIZES. The last three channels
    estimate immediate value, new road failure and road repair. Incomplete windows
    return the anchor, false eligibility and NaN estimates. A nonzero anchor is
    always preserved, even when a complete window has a better free candidate.
    """
    if isinstance(version, str):
        version = version.removeprefix("mem70-")
    if version not in VERSIONS or arm not in ARMS:
        raise ValueError(f"Expected version in {VERSIONS} and arm in {ARMS}")
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda") or not isinstance(bf16, bool):
        raise ValueError("Expected a CPU or CUDA device and a Boolean bf16 flag")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use device='cpu' for portable inference.")
        dev = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
        with torch.cuda.device(dev):
            if bf16 and not torch.cuda.is_bf16_supported():
                raise RuntimeError("The requested GPU does not support bfloat16")
    known = _validate(batch)
    shape = (len(known), 25)
    result = dict(action=batch["anchor"].astype(np.int64), probabilities=np.full((*shape, mw.WIDTH+3), np.nan),
                  road_risk=np.full(shape, np.nan), eligible=np.zeros(shape, bool), utility=np.full(shape, np.nan))
    if not known.any():
        return result
    stem = arm if arm.endswith("_static") else f"{version}_{arm}"
    models, curve, cut = _networks(stem, dev)
    data = {k: batch[k][known].astype(np.float32, copy=False) for k in mw.FIELDS}
    normalized = mw.normalize(data, _normalization(version))
    inputs = mw.design(normalized, arm, np.arange(int(known.sum())))
    tensors = tuple(torch.as_tensor(x, device=dev) for x in inputs)
    predictions = []
    for model in models:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(*tensors)
        predictions.append(mw.predict(logits.float()).cpu().numpy())
    prob = np.stack(predictions).astype(np.float64).mean(0)
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Nonfinite or invalid readout probabilities")
    road = rt.calibrate_probability(prob[..., mw.WIDTH + 1], curve)
    wa, student, now, future, paths = (batch[k][known].astype(np.float64, copy=False)
                                       for k in ("wa_risk", "student", "now", "future", "paths"))
    base = dict(risk=np.maximum(wa, student), student=student, now=now, future=future,
                joint=now[:, :, None]*future)
    proposal = rt.revised("both", paths, base, road, prob[..., mw.WIDTH])
    result["action"][known] = rt.anchored(proposal, cut, result["action"][known], np.ones(len(prob), bool))
    result["probabilities"][known] = prob
    result["road_risk"][known] = road
    result["eligible"][known] = proposal.eligible
    result["utility"][known] = proposal.utility
    return result
