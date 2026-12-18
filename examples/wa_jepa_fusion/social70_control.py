"""Two 4 s native LQR rollouts from current ego state and predicted local plans only."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from peer_rank_paths import LAB, read, sha
from recover70_data import propagate, np, threadpool_limits
from navhard_semantic_planner import (PDMSimulator, TrajectorySampling, StateSE2,
    EgoState, StateVector2D, TimePoint, get_pacifica_parameters, transform_trajectory,
    get_trajectory_as_array, Trajectory)

V3 = LAB / "value70-v3"
V2 = LAB / "recover70-v2"
OUT = LAB / "social70-v2"
SIM = LAB.parent / "wa-jepa-official/navsim-v2.2/navsim/planning/simulation/planner/pdm_planner/simulation"
WORKERS = 4
BATCH = 8


def inputs():
    """Use the sealed order and read only token, candidate paths and current x."""
    tail = OUT / "tail.npz"
    assert sha(tail) == read(OUT / "tail.json")["data"]
    with np.load(tail, allow_pickle=False) as z:
        tokens, second = z["token"], z["paths"]
    assert len(set(tokens)) == len(tokens) == 1857 and second.shape == (1857, 6, 8, 3)
    labels = read(V3 / "labels.json")["files"]
    assert set(tokens[:1149]) == set(labels)
    paths, x = [], []
    for t in tokens[:1149]:
        file = V3 / "training" / (t + ".npz")
        assert sha(file) == labels[t]
        with np.load(file, allow_pickle=False) as z:
            assert z["token"].item() == t
            paths.append(z["paths"])
            x.append(z["x"][:, 11:18])
    manifest = read(V2 / "MANIFEST.json")
    for name in ("observations.npz", "extra.npz"):
        file = V2 / name
        assert sha(file) == manifest[file.relative_to(LAB.parents[1]).as_posix()]
        with np.load(file, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["token"], tokens[len(paths):len(paths)+len(z["token"])])
            paths.extend(z["paths"])
            x.extend(z["x"][:, :, 11:18])
    first, x = np.asarray(paths), np.asarray(x)
    assert first.shape == (1857, 25, 8, 3) and x.shape == (1857, 25, 7)
    assert all(np.isfinite(v).all() for v in (first, second, x))
    assert (x[:, :, 3:] == x[:, :1, 3:]).all()
    # Keep precomputed endpoint poses separate from all controller inputs.
    return tokens, first, second, x[:, :, 3:], x[:, :, :3]


def interpolate(plans):
    """Same local unwrapped-yaw interpolation as value70_labels.evaluate_next."""
    knots = np.zeros((*plans.shape[:-2], 9, 3))
    knots[..., 1:, :] = plans
    knots[..., 2] = np.unwrap(knots[..., 2], axis=-1)
    idx = np.arange(40) // 5
    f = (np.arange(40) % 5)[:, None] / 5.
    series = knots[..., idx, :] * (1.-f) + knots[..., idx+1, :] * f
    return np.concatenate((series, knots[..., -1:, :]), axis=-2)


def run_lqr(sim, start, xyz):
    ctrl = np.zeros((len(start), 41, 11))
    ctrl[:, :, :3] = xyz.reshape(-1, 41, 3)
    ctrl[:, :, 2] = np.arctan2(np.sin(ctrl[:, :, 2]), np.cos(ctrl[:, :, 2]))
    np.testing.assert_allclose(ctrl[:, 0, :3], start[:, :3], rtol=0., atol=1.e-8)
    ctrl[:, 0] = start
    return propagate(sim, start, ctrl)


def simulate(first, second, dynamics, check=False):
    n = len(first)
    sim = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=.1))
    sim._motion_model._vehicle = get_pacifica_parameters()
    sim._tracker._discretization_time = .1
    start = np.zeros((n * 25, 11))
    start[:, 3:7] = dynamics.reshape(-1, 4)
    current = run_lqr(sim, start, interpolate(first))
    native_error = None
    if check:
        ego = EgoState.build_from_rear_axle(StateSE2(0., 0., 0.), StateVector2D(*start[0, 3:5]),
              StateVector2D(*start[0, 5:7]), 0., TimePoint(0), get_pacifica_parameters())
        sampling = TrajectorySampling(num_poses=8, interval_length=.5)
        requests = [get_trajectory_as_array(transform_trajectory(Trajectory(p, sampling), ego),
                    sim.proposal_sampling, ego.time_point) for p in first[0]]
        native = sim.simulate_proposals(np.stack(requests), ego)
        np.testing.assert_allclose(current[:25], native, rtol=0., atol=1.e-7)
        native_error = float(np.abs(current[:25] - native).max())

    # Transform the six local requests at each actually reached rear axle.
    # Keep velocity, acceleration, steering and angular components across t=4.
    ends = current[:, -1].reshape(n, 25, 1, 1, 11)
    a, b, yaw = (ends[..., k] for k in range(3))
    c, s = np.cos(yaw), np.sin(yaw)
    local = interpolate(second)[:, None]
    x, y, angle = (local[..., k] for k in range(3))
    absolute = np.stack((a+c*x-s*y, b+s*x+c*y, yaw+angle), axis=-1)
    reached = np.repeat(current[:, -1], 6, axis=0)
    future = run_lqr(sim, reached, absolute)
    np.testing.assert_array_equal(future[:, 0], reached)
    return (current[:, 5::5, :3].reshape(n, 25, 8, 3).copy(),
            future[:, 5::5, :3].reshape(n, 25, 6, 8, 3).copy(), native_error)


def main():
    clock = time.monotonic()
    token, front, tail, dynamics, end = inputs()
    first = np.empty_like(front, dtype=np.float32)
    second = np.empty((len(token), 25, 6, 8, 3), dtype=np.float32)
    errors = np.zeros(len(token))
    checks = {}
    batches = [slice(j, min(j+BATCH, high)) for low, high in ((0, 1149), (1149, 1525), (1525, 1857))
               for j in range(low, high, BATCH)]

    def batch(span):
        return simulate(front[span], tail[span], dynamics[span], span.start in (0, 1149, 1525))

    with threadpool_limits(limits=1), ThreadPoolExecutor(WORKERS) as pool:
        for j, (span, (p, q, error)) in enumerate(zip(batches, pool.map(batch, batches), strict=True)):
            np.testing.assert_allclose(p[:, :, -1], end[span], atol=1.e-7, rtol=0.)
            errors[span] = np.abs(p[:, :, -1] - end[span]).max(axis=(1, 2))
            first[span], second[span] = p, q
            if error is not None:
                checks[str(token[span.start])] = error
            if j % 25 == 0:
                print("through", span.stop, "of", len(token), "seconds", round(time.monotonic()-clock, 2), flush=True)
    assert len(checks) == 3 and np.isfinite(first).all() and np.isfinite(second).all()
    dest = OUT / "control.npz"
    np.savez_compressed(dest, token=token, first=first, second=second)
    sources = [V3 / "labels.json", V2 / "MANIFEST.json", V2 / "observations.npz", V2 / "extra.npz",
               OUT / "tail.npz", OUT / "tail.json", Path(__file__).with_name("recover70_data.py"),
               *[SIM / (k + ".py") for k in ("pdm_simulator", "batch_lqr", "batch_lqr_utils", "batch_kinematic_bicycle")]]
    report = dict(data=sha(dest), code=sha(Path(__file__)), command="python -B examples/wa_jepa_fusion/social70_control.py",
                  refs={p.relative_to(LAB.parents[1]).as_posix(): sha(p) for p in sources},
                  numpy=np.__version__, workers=WORKERS, batch=BATCH, first=first.shape, second=second.shape,
                  inputs="V3 and V2 current paths and x[14:18], predicted tail. x[11:14] is a readback check only.",
                  frame="local rear axle at t=0, x forward and y left in m, yaw rad",
                  sampling_s=.5, control_s=.1, first_times_s=[.5, 4.], second_times_s=[4.5, 8.],
                  initial_state="All 11 reached components passed from each first action to its six continuations",
                  dtype="float32 storage, float64 simulation", checks_full_initial_rollout=checks,
                  max_endpoint_error=float(errors.max()), max_endpoint_train=float(errors[:1149].max()),
                  max_endpoint_eval=float(errors[1149:].max()),
                  max_endpoint_storage_error=float(np.max(np.abs(first[:, :, -1]-end))))
    (OUT / "control.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("finished", time.monotonic()-clock, report["data"], report["max_endpoint_error"], flush=True)


if __name__ == "__main__":
    main()
