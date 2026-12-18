"""B8/C8 signed road distance in metres. Positive values are inside the predicted road.

The metric grid starts at (-4, -24) m at the latest rear axle and advances by
0.5 m per cell, first forward then left. No sensor files or labels are needed.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from qinmeng_worldmodel import gaussian_road as geo

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "fields"
CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_B0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_R2")
SEEDS = (731, 732)


# Inference-only definitions from gsroad_train.py, without the training runtime.
def conv(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=conv(35,16)
        self.down=conv(16,24,2)
        self.scene=nn.Sequential(conv(24,32,2),conv(32,32),conv(32,32))
        self.mid=conv(56,24)
        self.end=nn.Sequential(conv(40,16),nn.Conv2d(16,2,1))

    def forward(self,x):
        a=self.stem(x)
        b=self.down(a)
        c=self.scene(b)
        def up(y):
            return F.interpolate(y,scale_factor=2,mode="bilinear",align_corners=False)
        d=self.mid(torch.cat([b,up(c)],1))
        v=self.end(torch.cat([a,up(d)],1)).float()
        return 8.*torch.tanh(v[:,0]),v[:,1]


def _arm(arm):
    if arm not in ("B8", "C8"):
        raise ValueError("Expected B8 or C8")


@lru_cache(maxsize=4)
def _models(arm, device):
    _arm(arm)
    nets = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            model = Field().float()
            with np.load(WEIGHTS / f"{arm}_{seed}.npz", allow_pickle=False) as z:
                params = {k: z[k] for k in z.files}
            if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in params.values()):
                raise ValueError("Invalid field parameters")
            model.load_state_dict({k: torch.from_numpy(x) for k, x in params.items()}, strict=True)
            nets.append(model.eval().to(device=device, memory_format=torch.channels_last))
    return nets


def _tensor(value, shape, device):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite floating-point array of shape {shape}")
    return torch.tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)


@torch.inference_mode()
def predict(projected, arm, *, device="cpu", bf16=False):
    """Convert [N,33,128,112] projections into [N,128,112] NumPy float32 SDFs.

    Use device='cuda', bf16=True for the original autocast mode. CPU uses
    FP32 convolutions and can differ from the archived CUDA results.
    """
    _arm(arm)
    device = torch.device(device)
    n = len(projected)
    if not n or device.type not in ("cpu", "cuda") or (bf16 and device.type != "cuda"):
        raise ValueError("Use a nonempty batch on CPU or CUDA. BF16 requires CUDA.")
    x = _tensor(projected, (n, 33, *geo.SIZE), device)
    xy = (geo.mesh(device) / x.new_tensor([60., 32.])).permute(2, 0, 1)
    # Both projected arrays and the two coordinate channels were stored in FP16.
    u = torch.cat((x, xy.expand(n, -1, -1, -1)), dim=1).half().contiguous(memory_format=torch.channels_last)
    if not torch.isfinite(u).all():
        raise ValueError("Projection outside FP16 range")
    models = _models(arm, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        v = u if bf16 else u.float()
        sdf = sum(model(v)[0] for model in models)/len(models)
    if not torch.isfinite(sdf).all():
        raise ValueError("Nonfinite road distance")
    return sdf.float().cpu().numpy()


@torch.inference_mode()
def project(rgb, patches, projection, arm, *, device="cpu"):
    """Four frames oldest first, eight cameras in CAMERAS order, batch N.

    RGB is uint8 [N,4,8,192,352,3]. Supply matching DINO features after the
    training PCA and scaling [N,4,8,24,16,32], and latest ego-to-pixel matrices
    [N,4,8,3,4] for the original 1920x1080 image. This does not encode images.
    Returns [N,33,128,112] float32. Small batches limit projection memory.
    """
    _arm(arm)
    rgb = np.asarray(rgb)
    n = len(rgb)
    if not n or rgb.shape != (n, 4, 8, 192, 352, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB [N,4,8,192,352,3]")
    x = torch.tensor(np.ascontiguousarray(rgb), device=device, dtype=torch.float32).movedim(-1, 3)/255.
    f = _tensor(patches, (n, 4, 8, 24, 16, 32), device)
    p = _tensor(projection, (n, 4, 8, 3, 4), device)
    xy = geo.mesh(device)
    views = [tuple(t[:, :, i:i+4].flatten(1, 2).contiguous() for t in (x, f, p)) for i in (0, 4)]
    (z1,t1,s1), (z2,t2,s2) = [geo.planes(a, c, xy) for a, _, c in views]
    den = (t1+t2).clamp_min(.0001)
    z, trust = (z1*t1+z2*t2)/den, torch.maximum(t1,t2)
    spread = torch.where(t1+t2>0, (s1*t1+s2*t2)/den, s1)
    left, right = [geo.lift(*v, xy, z, trust, spread) for v in views]
    a, b = left[:,27:28], right[:,27:28]
    mix = (left*a+right*b)/(a+b).clamp_min(1./16)
    grid = torch.cat([mix[:,:27], .5*(a+b), torch.maximum(left[:,28:29], right[:,28:29]),
                      mix[:,29:30], left[:,30:]], 1)
    if arm == "C8":
        grid = geo.splat(grid, xy, z, geo.scales(xy, trust, spread))
    if not torch.isfinite(grid).all():
        raise ValueError("Projection failed")
    return grid.float().cpu().numpy()
