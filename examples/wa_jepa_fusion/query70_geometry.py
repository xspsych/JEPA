"""Current-frame WA patch coordinates of each first-action controller footprint."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import social70_panel_vision as pv
from social70_detect import CAMS, LAB, hc, np, read, sha, torch
from navhard_infer import WorldModelFeatureBuilder, PRESET
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from panel import yaml
from threadpoolctl import threadpool_limits

ROOT = LAB.parents[1]
SOCIAL = LAB / "social70-v2"
OUT = LAB / "query70-b"
POINTS = ("center", "front_left", "front_right", "rear_left", "rear_right")


def footprint(poses):
    """Local z=0 points. The controller origin is the rear axle, not the box center."""
    car = get_pacifica_parameters()
    front, back, half = car.front_length, -car.rear_length, car.width / 2.
    dx = np.array([(front+back)/2., front, front, back, back])
    dy = np.array([0., half, -half, half, -half])
    angle = poses[..., 2:3]
    c, s = np.cos(angle), np.sin(angle)
    xy = poses[..., None, :2] + np.stack([c*dx-s*dy, s*dx+c*dy], axis=-1)
    np.testing.assert_allclose(xy[..., 0, :], xy[..., 1:, :].mean(-2), atol=1.e-12, rtol=0.)
    return np.concatenate([xy, np.zeros_like(xy[..., :1])], axis=-1)


def project(poses, k, rotation, origin, size):
    """Use the inverse of social70_detect.project, with explicit pixel-center convention."""
    xyz = footprint(poses.astype(float)).reshape(len(poses), 1, -1, 3)
    local = (xyz - origin[:, :, None]) @ np.linalg.inv(rotation).swapaxes(-1, -2)
    image = local @ k.swapaxes(-1, -2)
    depth = local[..., 2]
    pixels = image[..., :2] / image[..., 2:].clip(1.e-8)
    # Projected raw pixel centers are integer-indexed. OpenCV area resize maps
    # (p+0.5) to full-frame boundary coordinates. This also holds at patch stride 16.
    uv = (pixels + .5) / size[:, :, None]
    visible = (depth > 1.e-6) & ((uv >= 0.) & (uv < 1.)).all(-1)
    uv[~visible] = 0.
    uv = uv.astype(np.float32)

    # Round-trip all visible rays through the camera-to-ego calibration.
    pix = uv.astype(float) * size[:, :, None] - .5
    ray = np.concatenate([pix, np.ones_like(pix[..., :1])], axis=-1)
    direction = ray @ (rotation @ np.linalg.inv(k)).swapaxes(-1, -2)
    assert (direction[..., 2][visible] < 0.).all()
    scale = -origin[:, :, None, 2] / np.where(visible, direction[..., 2], -1.)
    foot = origin[:, :, None, :2] + direction[..., :2] * scale[..., None]
    error = np.linalg.norm(foot - xyz[..., :2], axis=-1)[visible].max(initial=0.)
    shape = (*poses.shape[:-1], 5, 4)
    return uv.transpose(0, 2, 1, 3).reshape(*shape, 2), visible.transpose(0, 2, 1).reshape(shape), float(error)


def image_size(path):
    with hc.Image.open(path) as image:
        return image.size


def check_resize(paths):
    config = yaml.safe_load(PRESET.read_bytes())
    cfg = config["data"]
    assert tuple(x.upper() for x in cfg["camera_names"]) == CAMS
    assert (cfg["frame_width"], cfg["frame_height"], config["model"]["patch_size"]) == (512, 256, 16)
    assert config["model"]["input_hw"] == [256, 512]
    builder = WorldModelFeatureBuilder(camera_names=list(CAMS))
    assert builder.resize_to == (256, 512)
    worst = 0.
    for file in paths:
        with hc.Image.open(file) as im:
            raw = np.asarray(im)
        actual = builder._image_tensor_from_camera(SimpleNamespace(image=raw)).numpy()
        expected = hc.picture(file).transpose(2, 0, 1).astype(np.float32) / 255. * 2. - 1.
        worst = max(worst, float(np.abs(actual-expected).max()))
    assert worst < 1.e-6
    return worst


def observations():
    # Reuse both frozen image bindings. Keep just the latest calibration and image size.
    original = read(SOCIAL / "detect.json")
    extra = read(pv.OUT / "vision.json")
    assert tuple(original["cameras"]) == tuple(extra["cameras"]) == CAMS
    assert sha(Path(pv.det.__file__)) == original["code"] == extra["source"]["ssd"]
    assert sha(Path(hc.__file__)) == original["source"]["binding"] == extra["source"]["wa"]
    assert sha(Path(pv.__file__)) == extra["code"]
    first_paths, first_packets = pv.det.bind()
    _, next_paths, next_packets, _ = pv.inputs(*pv.roster())
    assert next_packets[0][0] == pv.CONTROL
    batches = ((SOCIAL, first_paths, first_packets), (pv.OUT, next_paths, next_packets[1:]))
    tokens, first, views = [], [], []
    for folder, paths, packets in batches:
        assert read(folder / "control.json")["data"] == sha(folder / "control.npz")
        with np.load(folder / "control.npz", allow_pickle=False) as z:
            assert z["token"].tolist() == [r[0] for r in packets]
            first.append(z["first"])
        for t, times, poses, frames in packets:
            assert times[-1] == 0. and np.all(poses[-1] == 0.) and len(frames[-1]) == 4
            tokens.append(t)
            views.append([(paths[i], k, r, tr) for i, k, r, tr in frames[-1]])
    assert len(first_packets) == 1857 and len(next_packets) == 295
    assert len(tokens) == len(set(tokens)) == 2151
    unique = list(dict.fromkeys(v[0] for row in views for v in row))
    with ThreadPoolExecutor(4) as pool:
        sizes = dict(zip(unique, pool.map(image_size, unique), strict=True))
    assert set(sizes.values()) == {(1920, 1080)}
    controls = [v[0] for i in (0, 1149, 1857, 1859) for v in views[i]]
    resize = check_resize(controls)
    values = [np.asarray([[v[j] for v in row] for row in views], dtype=float) for j in range(1, 4)]
    values.append(np.asarray([[sizes[v[0]] for v in row] for row in views], dtype=float))
    assert all(np.isfinite(a).all() for a in values)
    assert all(a.shape == (2151, 4, 3, 3) for a in values[:2]) and values[2].shape == (2151, 4, 3)
    assert np.all(values[2][..., 2] > 0.)
    return np.array(tokens), np.concatenate(first), values, len(unique), resize


def main():
    torch.set_num_threads(1)
    hc.cv2.setNumThreads(1)
    token, first, calibration, unique, resize = observations()
    assert first.shape == (2151, 25, 8, 3) and np.isfinite(first).all()
    shape = (2151, 25, 8, 5, 4)
    visible = np.empty(shape, dtype=bool)
    uv = np.empty((*shape, 2), dtype=np.float32)
    worst = 0.
    for start in range(0, len(token), 32):
        span = slice(start, start+32)
        uv[span], visible[span], error = project(first[span], *(x[span] for x in calibration))
        worst = max(error, worst)
    assert worst < .002 and np.isfinite(uv).all() and uv.min() >= 0. and uv.max() <= 1.
    assert not uv[~visible].any()
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "geometry.npz"
    np.savez_compressed(dest, token=token, uv=uv, visible=visible)
    with np.load(dest, allow_pickle=False) as z:
        for key, val in (("token", token), ("uv", uv), ("visible", visible)):
            np.testing.assert_array_equal(z[key], val)
    refs = [Path(pv.det.__file__), Path(pv.__file__), Path(hc.__file__), PRESET,
            PRESET.parents[1] / "eval/navsim_agent.py",
            LAB.parent / "wa-jepa-official/nuplan-v1.2/nuplan/common/actor_state/vehicle_parameters.py",
            SOCIAL / "detect.json", pv.OUT / "vision.json",
            *[d / name for d in (SOCIAL, pv.OUT) for name in ("control.npz", "control.json")]]
    report = dict(data=sha(dest), code=sha(Path(__file__)), command="python -B examples/wa_jepa_fusion/query70_geometry.py",
        refs={p.relative_to(ROOT).as_posix(): sha(p) for p in refs},
        calibration_sha256=hashlib.sha256(b"".join(x.tobytes() for x in calibration)).hexdigest(),
        shapes=dict(token=token.shape, uv=uv.shape, visible=visible.shape),
        cameras=CAMS, points=POINTS, offsets_m=footprint(np.zeros((1, 3)))[0].tolist(),
        source="Control first poses, 0.5 to 4.0 s in current rear-axle frame. Flat ground z=0.",
        projection="Current camera K, R, t. Positive depth, in-frame only. No occlusion test. Invalid UV = zero.",
        grid="(pixel + 0.5) / (width, height), full image INTER_AREA 1920x1080 to 512x256, no crop. "
             "Use grid=2*uv-1, align_corners=False for 16x32 patch features. Mask invalid samples.",
        images=unique, resize_control_images=16, resize_max_error=resize, max_backprojection_error_m=worst,
        visible_by_camera=visible.sum(axis=(0, 1, 2, 3)).tolist(),
        point_fraction_any_view=visible.any(-1).mean(axis=(0, 1, 2)).tolist(),
        time_fraction_any_point=visible.any(axis=(-1, -2)).mean(axis=(0, 1)).tolist(),
        windows_all_masked=int((~visible.any(axis=(1, 2, 3, 4))).sum()))
    (OUT / "geometry.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["data"], report["visible_by_camera"], report["windows_all_masked"], worst, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
