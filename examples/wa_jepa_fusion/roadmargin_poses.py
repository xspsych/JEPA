"""CPU-only 10 Hz body corners from current motion and submitted local plans."""
from pathlib import Path
import hashlib
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import social70_control as ctrl
from social70_control import LAB, V3, SIM, np, read, sha, threadpool_limits

OUT = LAB / "roadmargin-v1"
SRC = LAB / "gsroad-v1"
GEO = LAB / "query70-b" / "geometry.json"
NAMES = ("front_left", "front_right", "rear_left", "rear_right")
SHAPE = (128, 112)
ORIGIN = (-4., -24.)
STEP = .5
BATCH = 32


def observations(tokens):
    """Only three NPZ members are accessed. Hash exactly the fields used here."""
    plans, states = [], []
    binding = hashlib.sha256()
    for t in tokens:
        with np.load(V3 / "training" / (t + ".npz"), allow_pickle=False) as z:
            assert z["token"].item() == t
            path = np.asarray(z["paths"], dtype=np.float64)
            state = np.ascontiguousarray(z["x"][:, 14:18], dtype=np.float64)
        assert path.shape == (25, 8, 3) and state.shape == (25, 4)
        assert np.isfinite(path).all() and np.isfinite(state).all()
        assert (state == state[:1]).all()
        plans.append(path)
        states.append(state)
        binding.update(t.encode("ascii"))
        binding.update(path.tobytes())
        binding.update(state.tobytes())
    return np.stack(plans), np.stack(states), binding.hexdigest()


def rollout(plans, current):
    sim = ctrl.PDMSimulator(ctrl.TrajectorySampling(num_poses=40, interval_length=.1))
    sim._motion_model._vehicle = ctrl.get_pacifica_parameters()
    sim._tracker._discretization_time = .1
    start = np.zeros((len(plans) * 25, 11))
    start[:, 3:7] = current.reshape(-1, 4)
    states = ctrl.run_lqr(sim, start, ctrl.interpolate(plans))
    return states[:, :, :3].reshape(len(plans), 25, 41, 3)


def corners(poses, offsets):
    a = poses[..., 2, None]
    c, s = np.cos(a), np.sin(a)
    u, v = offsets.T
    return poses[..., None, :2] + np.stack([c*u - s*v, s*u + c*v], axis=-1)


def main():
    idx = SRC / "roster.json"
    meta = read(SRC / "inputs.json")
    assert meta["roster"] == sha(idx) and meta["georef"] == sha(GEO)
    rows = read(idx)["rows"]
    tokens = [r["token"] for r in rows]
    assert len(set(tokens)) == len(tokens) == 1149
    geo = read(GEO)
    assert tuple(geo["points"][1:]) == NAMES
    offsets = np.asarray(geo["offsets_m"])[1:, :2]
    plans, initial, inputs_sha = observations(tokens)
    xy = np.empty((len(tokens), 25, 41, 4, 2), dtype=np.float32)
    for j in range(0, len(tokens), BATCH):
        sl = slice(j, j+BATCH)
        xy[sl] = corners(rollout(plans[sl], initial[sl]), offsets)
    assert np.isfinite(xy).all() and (xy[:, :, 0] == offsets.astype("f4")).all()
    # The old geometry is a readback check, never an input to the replay.
    check = SRC / "inputs.npz"
    assert sha(check) == meta["data"]
    with np.load(check, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"], tokens)
        half = z["xy"]
    error = float(np.max(np.abs(xy[:, :, 5::5] - half)))
    assert error < 1.e-4, error
    low = xy.min(axis=(0,1,2,3))
    high = xy.max(axis=(0,1,2,3))
    assert (low >= ORIGIN).all() and (high <= ORIGIN + STEP*(np.array(SHAPE)-1)).all()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "poses.npz"
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez_compressed(f, token=np.asarray(tokens), xy=xy)
    with np.load(dest, allow_pickle=False) as z:
        assert set(z.files) == {"token", "xy"}
        np.testing.assert_array_equal(z["token"], tokens)
        np.testing.assert_array_equal(z["xy"], xy)
    files = [idx, GEO, check, SRC/"inputs.json", Path(ctrl.__file__),
             Path(ctrl.__file__).with_name("recover70_data.py"),
             *[SIM/(n+".py") for n in ("pdm_simulator", "batch_lqr", "batch_lqr_utils",
                                         "batch_kinematic_bicycle")]]
    stats = dict(source=sha(Path(__file__)), data=sha(dest),
                 refs={p.relative_to(LAB.parents[1]).as_posix():sha(p) for p in files},
                 inputs="value70-v3/training/{token}.npz: token, paths, current x[:,14:18]",
                 input_fields_sha256=inputs_sha, batch=BATCH, shape=list(xy.shape),
                 dtype="float32", corners=list(NAMES), frame="rear axle at t=0, x forward, y left, metres",
                 times_s=[i/10 for i in range(41)], dt_s=.1, half_second_max_error_m=error,
                 grid=dict(origin_m=list(ORIGIN), shape=list(SHAPE), step_m=STEP,
                           min_xy_m=low.tolist(), max_xy_m=high.tolist(), all_in_domain=True))
    report = dest.with_suffix(".json")
    if report.exists():
        assert read(report) == stats
    else:
        report.write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print("verified", xy.shape, "max_error", error, "xy limits", low, high, "sha", stats["data"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
