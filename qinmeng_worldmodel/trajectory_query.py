"""Action queries over spatial, frozen WA tokens. No files, labels, phase IDs or maps."""
import math
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("attention", "pooled", "shared")
VIEWS, TIMES, HEIGHT, WIDTH, CHANNELS = 4, 2, 16, 32, 64
HEADS, DIM = 4, 16
TILES = VIEWS * HEIGHT * WIDTH


def footprint_bias(uv, visible):
    """Log bias per head and camera patch, shared over the two WA time slots.

    uv is B x K x 8 x 5 x 4 x 2. Pixel centers are at half grid offsets.
    Invisible points add zero evidence. Out-of-view trajectories keep global attention.
    """
    if uv.ndim != 6 or uv.shape[2:] != (8, 5, VIEWS, 2) or visible.shape != uv.shape[:-1]:
        raise ValueError("Expected eight poses, five footprint points and four views")
    if visible.dtype != torch.bool:
        raise ValueError("Visibility must be boolean")
    b, k = uv.shape[:2]
    xy = torch.where(visible[..., None], uv.float(), 0.)
    x, y = xy[..., 0] * WIDTH - .5, xy[..., 1] * HEIGHT - .5
    left, top = x.floor(), y.floor()
    fx, fy = x - left, y - top
    # Center and corners for approach, then each side independently in the second half.
    heads = torch.tensor([[0] * 5] * 4 + [[1, 1, 2, 1, 2]] * 4, device=uv.device)
    cam = torch.arange(VIEWS, device=uv.device)
    offset = (heads[..., None] * VIEWS + cam) * HEIGHT * WIDTH
    field = torch.zeros((b, k, 3 * TILES), device=uv.device)
    for i, wx in enumerate((1. - fx, fx)):
        for j, wy in enumerate((1. - fy, fy)):
            col = (left.long() + i).clamp(0, WIDTH - 1)
            row = (top.long() + j).clamp(0, HEIGHT - 1)
            loc = offset + row * WIDTH + col
            field.scatter_add_(2, loc.flatten(2), (wx * wy * visible).flatten(2))
    field = field.reshape(-1, 1, HEIGHT, WIDTH)
    blurred = F.avg_pool2d(field, kernel_size=3, stride=1, padding=1)
    field = (.4 * field + .6 * blurred).reshape(b, k, 3, TILES)
    field = field / field.amax(-1, keepdim=True).clamp_min(.05)
    return torch.log1p(256. * field).permute(0, 2, 1, 3).contiguous()


def positions():
    """Camera and time indicators plus continuous UV coordinates and harmonics."""
    v, y, x, t = torch.meshgrid(torch.arange(VIEWS), torch.arange(HEIGHT),
                                torch.arange(WIDTH), torch.arange(TIMES), indexing="ij")
    z = torch.stack(((x + .5) / WIDTH, (y + .5) / HEIGHT), -1)
    return torch.cat([F.one_hot(v, VIEWS), F.one_hot(t, TIMES), 2*z-1.,
                      torch.sin(z*math.pi*2), torch.cos(z*math.pi*2)], -1).reshape(TILES*TIMES, -1)


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


class TrajectoryQuery(nn.Module):
    """Score all current actions with a shared set of spatial keys and values."""
    def __init__(self, width, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown query mode")
        self.mode = mode
        self.register_buffer("coords", positions(), persistent=False)
        self.action = nn.Sequential(mlp(width * 2, 96, 64), nn.LayerNorm(64))
        self.scene = nn.Linear(CHANNELS, 2 * HEADS * DIM)
        self.position = nn.Linear(self.coords.size(-1), 2 * HEADS * DIM, bias=False)
        self.query = nn.Linear(64, HEADS * DIM)
        self.visual = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 48))
        self.fusion = nn.Sequential(mlp(64 + 48 * 2, 80, 64), nn.LayerNorm(64))
        self.readout = nn.Linear(64, 6)
        self.harm = mlp(128, 48, 4)
        self.continuation = mlp(64 + 24, 64, 6)
        with torch.no_grad():
            self.harm[-1].bias.copy_(torch.tensor([-2., -1.5, -2., -6.]))
            self.readout.bias.fill_(1.5)

    def attend(self, action, image, bias, inspect=False):
        b, k = action.shape[:2]
        if image.shape != (b, VIEWS, TIMES, HEIGHT, WIDTH, CHANNELS):
            raise ValueError("Expected a 4-view WA packet")
        if bias.shape != (b, 3, k, TILES):
            raise ValueError("Inconsistent action geometry")
        if self.mode == "pooled":
            image = image.float().mean((3, 4), keepdim=True).expand_as(image)
        if self.mode == "shared":
            action, bias = action[:, :1], bias[:, :, :1]
        n = action.shape[1]
        z = image.permute(0, 1, 3, 4, 2, 5).reshape(b, TILES*TIMES, CHANNELS)
        kv = self.scene(z) + self.position(self.coords)
        key, value = kv.view(b, TILES*TIMES, 2, HEADS, DIM).permute(2, 0, 3, 1, 4).unbind(0)
        query = self.query(action).reshape(b, n, HEADS, DIM).transpose(1, 2)
        logits = (query @ key.transpose(-1, -2)) * (DIM ** -.5)
        spatial = logits[:, 1:].reshape(b, 3, n, TILES, TIMES)
        guided = spatial + bias.to(logits.dtype).unsqueeze(-1)
        all_logits = torch.cat([logits[:, :1], guided.flatten(-2)], dim=1)
        weight = F.softmax(all_logits, dim=-1)
        out = (weight @ value).transpose(1, 2).reshape(b, n, HEADS*DIM)
        out = self.visual(out).expand(b, k, -1)
        return (out, weight) if inspect else out

    def forward(self, state, tail_geometry, image, bias):
        if state.ndim != 3 or tail_geometry.shape != (*state.shape[:2], 24):
            raise ValueError("Current and continuation action shapes disagree")
        action = self.action(torch.cat([state, state-state[:, :1]], -1))
        vision = self.attend(action, image, bias)
        latent = self.fusion(torch.cat([action, vision, vision-vision[:, :1]], -1))
        current = self.readout(latent)
        risk = self.harm(torch.cat([latent, latent-latent[:, :1]], -1))
        later = self.continuation(torch.cat([latent, tail_geometry], -1))
        # score, four relative risks, pass-all, six conditional rewards, four absolute passes
        return torch.cat([current[..., :1], risk, current[..., 1:2], later, current[..., 2:]], -1)


def decode(raw):
    probability = raw.float().sigmoid()
    now = probability[..., :6]
    # There can be no relative regression on an identical reference choice.
    mask = torch.zeros_like(now[..., 1:5])
    mask[:, 1:] = 1.
    now = torch.cat([now[..., :1], now[..., 1:5]*mask, now[..., 5:6]], -1)
    return now, now[..., :1] * probability[..., 6:12]
