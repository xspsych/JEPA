"""CPU LQR replay for 708 main and 294 panel windows in query70_geometry order."""
from pathlib import Path
import json

import roadmargin_poses as replay
from roadmargin_poses import (LAB, OUT, GEO, NAMES, ORIGIN, SHAPE, STEP, BATCH,
                              np, sha, read, threadpool_limits, ctrl)

ROOT = LAB.parents[1]
MAIN, PANEL = ctrl.OUT, ctrl.OUT / "panel"
SOURCES = [ctrl.V2/"observations.npz", ctrl.V2/"extra.npz", PANEL/"inputs.npz"]


def inputs():
    main = read(MAIN/"control.json")
    panel = read(PANEL/"prepared.json")
    tokens, requests, dynamics = [], [], []
    for path in SOURCES:
        is_panel = path.parent == PANEL
        expected = (panel["refs"][path.name] if is_panel
                    else main["refs"][path.relative_to(ROOT).as_posix()])
        assert sha(path) == expected
        with np.load(path, allow_pickle=False) as z:
            tokens.append(z["token"])
            requests.append(z["paths"])
            dynamics.append(z["camera" if is_panel else "x"][:, :, 14:18])
    assert [len(t) for t in tokens] == [376, 332, 294]
    token = np.concatenate(tokens)
    plans = np.concatenate(requests).astype(np.float64)
    current = np.concatenate(dynamics).astype(np.float64)
    assert len(set(token)) == len(token) == 1002
    assert plans.shape == (1002, 25, 8, 3) and current.shape == (1002, 25, 4)
    assert np.isfinite(plans).all() and np.isfinite(current).all()
    assert (current == current[:, :1]).all()
    return token, plans, current


def check_readback(token, xy, offsets, geometry):
    # Reference control states are predictions from existing plans. Only used
    # after the replay to check order, initial state and controller consistency.
    assert sha(GEO.with_suffix(".npz")) == geometry["data"]
    with np.load(GEO.with_suffix(".npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(token, z["token"][1149:])
    errors = {}
    for folder, span, skip in ((MAIN, slice(708), 1149), (PANEL, slice(708, None), 0)):
        file = folder / "control.npz"
        assert sha(file) == geometry["refs"][file.relative_to(ROOT).as_posix()]
        with np.load(file, allow_pickle=False) as z:
            np.testing.assert_array_equal(token[span], z["token"][skip:])
            reference = replay.corners(z["first"][skip:].astype(float), offsets)
        errors["main" if skip else "panel"] = float(np.abs(xy[span, :, 5::5] - reference).max())
    assert max(errors.values()) < 1.e-4, errors
    return errors


def main():
    geometry = read(GEO)
    assert tuple(geometry["points"][1:]) == NAMES
    offsets = np.asarray(geometry["offsets_m"])[1:, :2]
    token, plans, current = inputs()
    xy = np.empty((len(token), 25, 41, 4, 2), dtype=np.float32)
    for j in range(0, len(token), BATCH):
        sl = slice(j, j+BATCH)
        xy[sl] = replay.corners(replay.rollout(plans[sl], current[sl]), offsets)
    assert np.isfinite(xy).all() and (xy[:, :, 0] == offsets.astype("f4")).all()
    errors = check_readback(token, xy, offsets, geometry)
    upper = np.asarray(ORIGIN) + STEP * (np.asarray(SHAPE)-1)
    outside = ((xy < ORIGIN) | (xy > upper)).any(-1)
    invalid = outside.any(axis=(2, 3))
    flagged = {str(token[i]): np.flatnonzero(invalid[i]).tolist()
               for i in np.flatnonzero(invalid.any(1))}
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "eval_poses.npz"
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez_compressed(f, token=token, xy=xy)
    with np.load(dest, allow_pickle=False) as z:
        assert set(z.files) == {"token", "xy"}
        np.testing.assert_array_equal(z["token"], token)
        np.testing.assert_array_equal(z["xy"], xy)
    files = [Path(replay.__file__), Path(ctrl.__file__), GEO, GEO.with_suffix(".npz"),
             PANEL/"prepared.json", *SOURCES,
             *[d/name for d in (MAIN, PANEL) for name in ("control.npz", "control.json")]]
    stats = dict(source=sha(Path(__file__)), data=sha(dest),
                 refs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                 inputs="token, candidate paths, current x (panel camera) [:,:,14:18]",
                 order="query70_geometry[1149:], 708 main then 294 panel",
                 batch=BATCH, shape=list(xy.shape), dtype="float32", corners=list(NAMES),
                 frame="rear axle at t=0, x forward, y left, metres",
                 times_s=[i/10 for i in range(41)], dt_s=.1,
                 half_second_max_error_m=max(errors.values()), errors_m=errors,
                 grid=dict(origin_m=list(ORIGIN), shape=list(SHAPE), step_m=STEP,
                           min_xy_m=xy.reshape(-1,2).min(0).tolist(),
                           max_xy_m=xy.reshape(-1,2).max(0).tolist(),
                           all_in_domain=not flagged, outside_points=int(outside.sum()),
                           outside_candidates=int(invalid.sum()), outside_windows=len(flagged),
                           outside_candidate_ids_by_token=flagged))
    report = dest.with_suffix(".json")
    if report.exists():
        assert read(report) == stats
    else:
        report.write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("verified", xy.shape, errors, "outside windows", len(flagged), "candidates",
          int(invalid.sum()), "corner samples", int(outside.sum()), "sha", stats["data"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
