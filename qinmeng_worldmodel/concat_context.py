"""Independent visual channels for a single action-conditioned predictor."""
import numpy as np


def aligned_channels(wa, dino):
    """Convert B x camera x time x channel packets to two B x time x feature arrays."""
    a = np.asarray(wa, dtype=np.float32)
    b = np.asarray(dino, dtype=np.float32)
    if a.ndim != 4 or a.shape[1:] != (4, 2, 512) or b.shape != (len(a), 4, 2, 384):
        raise ValueError("Expected aligned WA and DINO packets")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite input")
    return tuple(x.transpose(0, 2, 1, 3).reshape(len(x), 2, -1) for x in (a, b))


def concatenate(wa, dino):
    """Separate contiguous blocks. No mixing weights, joint projection or cross queries."""
    a, b = np.asarray(wa), np.asarray(dino)
    if (a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2] or
            a.shape[1] != 2 or not a.shape[-1] or not b.shape[-1]):
        raise ValueError("Both encoders require the same batch and two time slots")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite branch")
    return np.concatenate((a, b), axis=-1).astype(np.float32, copy=False)


def fit_projection(x, width=48):
    """Fit one branch on training windows only, using the last observed time slot."""
    from sklearn.utils.extmath import randomized_svd
    v = np.asarray(x, dtype=np.float64)[:, 1]
    if v.ndim != 2 or width > min(v.shape) or width < 1 or not np.isfinite(v).all():
        raise ValueError("Invalid projection input")
    center = v.mean(0)
    _, s, vt = randomized_svd(v-center, n_components=width, n_iter=6, random_state=7001)
    return dict(center=center.astype(np.float32), basis=vt.T.astype(np.float32),
                scale=(s/np.sqrt(len(v))).clip(.0001).astype(np.float32))


def project(x, stats):
    z = ((x-stats["center"])@stats["basis"])/stats["scale"]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite latent")
    return z.clip(-6., 6.).astype(np.float32)


def visual_inputs(wa, dino, projected_wa, projected_dino, mode):
    """The raw branch ablations zero one slot without changing parameter counts."""
    if mode == "concat48":
        return concatenate(projected_wa[..., :24], projected_dino[..., :24])
    if mode == "wa48":
        return projected_wa
    if mode == "dino48":
        return projected_dino
    if mode in ("concat_full", "wa_full", "dino_full"):
        a = np.zeros_like(wa) if mode == "dino_full" else wa
        b = np.zeros_like(dino) if mode == "wa_full" else dino
        return concatenate(a, b)
    raise ValueError("Unknown input variant")
