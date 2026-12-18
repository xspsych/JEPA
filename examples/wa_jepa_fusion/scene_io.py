"""Lossless WA-JEPA context observations and native scene/trajectory readout."""
from functools import lru_cache
import hashlib
import json
import os
import pickle
from unittest.mock import patch

from generate import describe, native, np, picture, torch
from panel import OUT

ROOT = OUT / "scene-state-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=2)
def log_frames(log):
    return pickle.loads((OUT / "data/logs" / (log + ".pkl")).read_bytes())


def rows():
    return json.loads((OUT / "panel.json").read_text())


def file_for(row):
    return ROOT / "observations" / (row["token"] + ".npz")


def setup():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    native.picture = picture
    return native.load_model()


@torch.inference_mode()
def encode_context(net, features):
    images = net.prepare_batch(features)["history_images"]
    future = images.new_zeros((1, net.num_future_frames, *images.shape[2:]))
    clip = net._make_full_clip(images, future)
    masks = net.mask_sampler.full_future_mask(1, device=clip.device)
    context = net._encode_scene_context(clip, masks.masks_x[0], 1)[0]
    layout = (net.num_cameras, net.mask_sampler.num_history_tokens // net.mask_sampler.tokens_per_step,
              net.mask_sampler.grid_h, net.mask_sampler.grid_w, context.shape[-1])
    return context.float().cpu().numpy().reshape(layout)


@torch.inference_mode()
def extract():
    observations = ROOT / "observations"
    observations.mkdir(parents=True, exist_ok=True)
    net, info = setup()
    tokens = []
    for i, row in enumerate(rows()):
        dest = file_for(row)
        if not dest.exists():
            end = row["index"]
            hist = log_frames(row["log"])[end-3:end+1]
            if hist[-1]["token"] != row["token"] or hist[-1]["timestamp"] != row["timestamp"]:
                raise ValueError("Mismatched history cutoff")
            features = native.features(hist)
            context = encode_context(net, features)
            temp = dest.with_suffix(".pending")
            with temp.open("wb") as stream:
                np.savez(stream, scene=context,
                         history=features["history_trajectory"][0].cpu().numpy(),
                         dynamics=features["ego_status"][0, 4:].cpu().numpy(),
                         command=int(features["navigation_command"].item()), token=row["token"])
            os.replace(temp, dest)
        tokens.append(row["token"])
        if (i+1) % 30 == 0:
            print("Encoded", i+1, flush=True)
    (ROOT / "encoder.json").write_text(json.dumps({"checkpoint": info["checkpoint_sha256"],
        "camera_order": native.CAMS, "tokens": tokens}, indent=2))


@torch.inference_mode()
def decode(net, scene, drive, command, *, with_descriptor=False):
    """Only the issued state and registered command reach either native head."""
    parameter = next(net.predictor.parameters())
    def tensor(x):
        return torch.as_tensor(x, device=parameter.device, dtype=parameter.dtype)
    context = tensor(scene).reshape(1, -1, scene.shape[-1])
    features = {"history_images": tensor(np.zeros((1, 4, 4, 3, 256, 512), dtype=np.float32)),
                "history_trajectory": tensor(drive[:12]).reshape(1, 4, 3),
                "ego_status": tensor(np.r_[np.eye(4)[command], drive[12:]])[None]}
    with patch.object(net, "_encode_scene_context", return_value=context):
        result = net.predict_future_scene_for_visualization(features, include_teacher=False)
    output = (result["pred_scene"][0].float().cpu().numpy(), result["pred_traj"][0].float().cpu().numpy())
    return (*output, describe(result)) if with_descriptor else output


if __name__ == "__main__":
    extract()
