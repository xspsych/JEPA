"""CPU-only sampling of frozen, camera-only distance fields. No targets or fitting."""
import json
import os
from pathlib import Path

import numpy as np
import gsroad_eval as ev


GS = ev.OUT
PANEL = GS.parent / "roadmargin-v1"
OUT = GS.parent / "roadfix-v1"
ARMS = ("A8", "B8", "C8")
SHAPE = (128, 112)
ORIGIN = ev.ORIGINS[SHAPE[1]]
STEP = ev.DEFAULT_STEP
CORNERS = ("front_left", "front_right", "rear_left", "rear_right")
TIMES = [i / 10 for i in range(41)]
BATCH = 64


def read(path):
    return json.loads(path.read_bytes())


def references():
    sources = [GS / "trained" / arm for arm in ARMS]
    sources.extend(PANEL / name for name in ("poses", "eval_poses", "panel_predictions"))
    files = [Path(ev.__file__), GS / "roster.json", GS / "projected8.json"]
    for source in sources:
        files.extend([source.with_suffix(".npz"), source.with_suffix(".json")])
    return {Path(os.path.relpath(p, OUT)).as_posix(): ev.sha(p) for p in files}


def aligned(tokens, requested):
    index = {t: i for i, t in enumerate(tokens)}
    assert len(index) == len(tokens) == len(requested) and set(index) == set(requested)
    return np.asarray([index[t] for t in requested])


def fields(tokens, panel):
    if panel:
        with np.load(PANEL / "panel_predictions.npz", allow_pickle=False) as data:
            ids = aligned(data["token"], tokens)
            return {k: data[k][ids] for k in ARMS}
    values = {}
    for arm in ARMS:
        with np.load(GS / "trained" / (arm + ".npz"), allow_pickle=False) as data:
            values[arm] = data["sdf"][aligned(data["token"], tokens)]
    return values


def sample_group(name, requested, dest, start):
    meta = read(PANEL / (name + ".json"))
    assert tuple(meta["corners"]) == CORNERS and meta["times_s"] == TIMES
    grid = meta["grid"]
    assert tuple(grid["origin_m"]) == ORIGIN and tuple(grid["shape"]) == SHAPE and grid["step_m"] == STEP
    with np.load(PANEL / (name + ".npz"), allow_pickle=False) as data:
        tokens = data["token"] if requested is None else requested
        xy = data["xy"][aligned(data["token"], tokens)]
    n = len(tokens)
    assert xy.shape == (n, 25, 41, 4, 2) and n == (1002 if requested is None else 1149)
    values = fields(tokens, panel=requested is None)
    assert all(v.shape == (n, *SHAPE) and v.dtype == np.float32 for v in values.values())
    outside = 0
    for i in range(0, n, BATCH):
        sl = slice(i, min(i + BATCH, n))
        out = slice(start + i, start + sl.stop)
        sample = ev.Sample(xy[sl], ORIGIN, STEP, SHAPE)
        outside += int((~sample.inside).sum())
        dest["valid"][out] = sample.inside.all(axis=(2, 3))
        for arm in ARMS:
            dest[arm][out] = sample(values[arm][sl])
            np.testing.assert_array_equal(np.isnan(dest[arm][out]), ~sample.inside)
            assert np.isfinite(dest[arm][out][sample.inside]).all()
    valid = dest["valid"][start:start+n]
    flagged = {str(tokens[i]): np.flatnonzero(~valid[i]).tolist() for i in np.flatnonzero(~valid.all(1))}
    assert flagged == grid.get("outside_candidate_ids_by_token", {})
    assert outside == grid.get("outside_points", 0)
    stats = dict(start=start, windows=n, complete_windows=int(valid.all(1).sum()),
                 valid_candidates=int(valid.sum()), invalid_candidates=int((~valid).sum()),
                 nan_corners_per_arm=outside)
    return tokens, stats


def main():
    OUT.mkdir(exist_ok=True)
    refs = references()
    for key, value in refs.items():
        if key.endswith(".npz"):
            assert read((OUT / key).with_suffix(".json"))["data"] == value, key
    panel = read(PANEL / "panel_predictions.json")
    roster = GS / "roster.json"
    rows = read(roster)["rows"]
    fit_drives = {r["drive"] for r in rows if r["split"] == "fit"}
    projected = read(GS / "projected8.json")
    assert tuple(projected["shape"]) == SHAPE and tuple(projected["origin"]) == ORIGIN
    for arm in ARMS:
        src = GS / "trained" / (arm + ".json")
        assert panel["models"][arm] == ev.sha(src)
        meta = read(src)
        assert meta["refs"]["roster"] == ev.sha(roster)
        assert meta["refs"]["projected"] == ev.sha(GS / "projected8.json")
        assert len(meta["oof"]) == 3 and sorted(sum(meta["oof"], [])) == sorted(fit_drives)
    arrays = {k: np.empty((2151, 25, 41, 4), dtype=np.float32) for k in ARMS}
    arrays["valid"] = np.empty((2151, 25), dtype=bool)
    ids = np.asarray([r["token"] for r in rows])
    first, train_info = sample_group("poses", ids, arrays, 0)
    second, eval_info = sample_group("eval_poses", None, arrays, len(first))
    arrays["token"] = np.concatenate([first, second])
    assert len(set(arrays["token"])) == 2151 and references() == refs
    path = OUT / "inputs.npz"
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(arrays)
        for key, expected in arrays.items():
            np.testing.assert_array_equal(saved[key], expected, strict=True)
    report = dict(source=ev.sha(Path(__file__)), data=ev.sha(path), refs=refs,
                  order="gsroad-v1/roster.json then roadmargin-v1/eval_poses.npz",
                  groups=dict(poses=train_info, eval_poses=eval_info),
                  shape=list(arrays["A8"].shape), fields=list(ARMS), dtype="float32", units="metres",
                  grid=dict(origin_m=ORIGIN, shape=SHAPE, step_m=STEP), corners=CORNERS, times_s=TIMES,
                  valid="All four corners at all 41 times in grid. Only out-of-grid samples are NaN.")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    info = path.with_suffix(".json")
    if info.exists():
        assert read(info) == json.loads(text)
    else:
        with info.open("x", encoding="utf-8") as f:
            f.write(text)
    print(report["groups"], report["data"], flush=True)


if __name__ == "__main__":
    main()
