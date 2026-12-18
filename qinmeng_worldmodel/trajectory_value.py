"""Stage-independent pairwise trajectory decisions. This module has no score or file access."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ValueEstimate:
    """Per candidate changes versus the reference, plus separate new-failure probabilities."""
    gain: np.ndarray
    harm: np.ndarray


@dataclass(frozen=True)
class Proposal:
    action: np.ndarray
    margin: np.ndarray
    eligible: np.ndarray
    utility: np.ndarray

    def select(self, threshold):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Expected a nonnegative finite decision threshold")
        return np.where(self.margin > threshold, self.action, 0)


def finite(name, x, shape):
    x = np.asarray(x)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name}, expected {shape} finite values")
    return x


def descriptors(paths, camera, history=None):
    """Keep each observation local. No split, stage, group or token features."""
    n = len(paths)
    p = finite("poses", paths, (n, 25, 8, 3))
    x = finite("camera", camera, (n, 25, 162))
    if history is not None:
        h = finite("history", history, (n, 25, 40))
    # V2's 18 kinematic features precede three blocks (early/late/extrapolated).
    # Each block contains pooled evidence, per-corner averages and two lateral probes.
    scene = x[:, :, 18:].reshape(n, 25, 3, 48)
    corners = scene[..., 12:36].reshape(n, 25, 3, 4, 6)
    left_right = corners[..., [0, 2], :].mean(-2) - corners[..., [1, 3], :].mean(-2)
    probes = scene[..., 36:42] - scene[..., 42:48]
    evidence = np.concatenate((scene[..., :12], left_right, probes), axis=-1)
    padded = np.pad(p, ((0, 0), (0, 0), (1, 0), (0, 0)))
    step = np.diff(padded, axis=2)
    yaw_rate = 2 * np.arctan2(np.sin(step[..., 2]), np.cos(step[..., 2]))
    speed = 2 * np.linalg.norm(step[..., :2], axis=-1)
    lat_acc = np.abs(speed*yaw_rate)
    actual = x[:, :, 11:14]
    error = actual - p[:, :, -1, :]
    error = np.concatenate((error[..., :2], np.sin(error[..., 2:])), axis=-1)
    motion = np.stack((speed[..., -1], speed.mean(2), speed.std(2),
                       yaw_rate.mean(2), yaw_rate.std(2), lat_acc.max(2),
                       lat_acc.mean(2), np.abs(np.diff(speed, axis=2)).max(2)), axis=-1)
    parts = [x[:, :, :18], evidence.reshape(n,25,-1), motion, error]
    if history is not None:
        parts.append(h)
    return np.concatenate(parts, axis=-1).astype(np.float32)


def pairs(state, paths, src, dst):
    """Return ordered pair features in the reference path's tangent frame."""
    src, dst = np.asarray(src), np.asarray(dst)
    if src.ndim != 1 or dst.shape != src.shape or len(src) == 0:
        raise ValueError("Expected equally sized nonempty action index lists")
    if any(a.dtype.kind not in "iu" or a.min()<0 or a.max()>=25 for a in (src,dst)):
        raise ValueError("Unknown action")
    a, b = paths[:,src], paths[:,dst]
    shift = b[...,:2] - a[...,:2]
    angle = a[...,2]
    along = shift[...,0]*np.cos(angle) + shift[...,1]*np.sin(angle)
    across = shift[...,1]*np.cos(angle) - shift[...,0]*np.sin(angle)
    da = b[...,2] - a[...,2]
    lateral = np.arctan2(np.sin(da), np.cos(da))
    windows = np.concatenate([v[:,:,[1,3,5,7]] for v in (along,across,lateral)],axis=2)
    dist = np.linalg.norm(shift,axis=-1)
    movement = np.stack((dist.mean(2),dist.max(2),np.abs(across).mean(2)),axis=-1)
    old, new = state[:,src], state[:,dst]
    return np.concatenate([old,new,new-old,windows,movement],axis=2,dtype=np.float32)


def estimate(models, state, paths):
    """Learn harm in the forward direction and enforce antisymmetry of relative gains."""
    n = len(paths)
    src = np.zeros(24,dtype=int)
    dst = np.arange(1,25)
    x = pairs(state,paths,src,dst).reshape(n*24,-1)
    y = pairs(state,paths,dst,src).reshape(n*24,-1)
    result = np.zeros((n,25,3))
    for index, head in enumerate(("now","fixed","replan")):
        reg = models[head]
        result[:,1:,index] = .5*(reg.predict(x)-reg.predict(y)).reshape(n,24)
    harm = np.zeros((n,25,4))
    harm[:,1:] = models["harm"].predict(x).reshape(n,24,4)
    return ValueEstimate(result,harm)


def propose(paths, forecast, mode="replan", risk_limit=.05):
    n = len(paths)
    p = finite("poses", paths, (n,25,8,3))
    gain = finite("gain", forecast.gain, (n,25,3))
    harm = finite("harm", forecast.harm, (n,25,4))
    if np.any((harm<0)|(harm>1)) or not 0 <= risk_limit <= 1:
        raise ValueError("Invalid risk or threshold")
    if np.any(gain[:,0]) or np.any(harm[:,0]):
        raise ValueError("Reference action must have zero incremental risk and gain")
    if mode == "mixed":
        advantage = .5*(gain[:,:,0]+gain[:,:,2])
    elif mode in ("now","fixed","replan"):
        advantage = gain[:,:,("now","fixed","replan").index(mode)]
    else:
        raise ValueError("Unknown value horizon")
    moved = np.linalg.norm(p[...,:2]-p[:,:1,:,:2],axis=-1)
    cost = .004*moved[:,:,-1]+.006*moved.mean(axis=-1)
    eligible = harm.max(axis=-1)<=risk_limit
    utility = advantage - cost - .5*harm.sum(axis=-1)
    k = np.argmax(np.where(eligible,utility,-np.inf),axis=1)
    margin = utility[np.arange(n),k]
    return Proposal(k,margin,eligible,utility)


def calibrate(proposal, hard, immediate, minimum=.02):
    """Reject ties with any harmful calibration event. Caller controls the held-drive split."""
    n=len(proposal.action)
    if n==0 or minimum<0 or not np.isfinite(minimum):
        raise ValueError("Invalid calibration set")
    h=finite("hard metrics",hard,(n,25,4))
    q=finite("current value",immediate,(n,25))
    idx=np.arange(n),proposal.action
    lost=(h[idx]<h[:,0]-1.e-10).any(axis=-1)
    lower=q[idx]<q[:,0]-.05
    return max(float(minimum),float(proposal.margin[lost|lower].max(initial=0.)))
