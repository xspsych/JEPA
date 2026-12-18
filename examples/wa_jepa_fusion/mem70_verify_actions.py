"""CPU-only audit of signed decisions from stored probabilities, independent of the planner."""
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "outputs/wa-jepa-fusion"
OUT, CF, ADV = (LAB/k for k in ("mem70-v1", "failure70-v1", "advantage70-v1"))
ARMS = ("B8_static", "C8_static", "B8_memory", "C8_memory", "B8_history", "C8_history")
WIDTH = 22
REFS = {}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bind(path, expected=None):
    path = path.resolve()
    key = Path(os.path.relpath(path, OUT)).as_posix()
    actual = digest(path)
    assert expected is None or actual == expected, key
    assert REFS.setdefault(key, actual) == actual
    return path


def compare(actual, stored):
    np.testing.assert_allclose(actual, stored, atol=2.e-14, rtol=0., equal_nan=True)
    return float(np.nanmax(np.abs(actual-stored)))


def domain(lock):
    """Recompute whole-window coverage from raw 10 Hz corners, without model masks."""
    meta = read(bind(OUT/"cache.json", lock["refs"]["cache.json"]))
    geom = LAB/"roadmargin-v1/eval_poses.json"
    info = read(bind(geom, meta["refs"]["../roadmargin-v1/eval_poses.json"]))
    with np.load(bind(geom.with_suffix(".npz"), info["data"]), allow_pickle=False) as z:
        token, xy = z["token"], z["xy"]
    assert xy.shape == (1002, 25, 41, 4, 2) and np.isfinite(xy).all()
    inside = ((xy >= (-4., -24.)) & (xy <= (59.5, 31.5))).all(-1)
    valid = inside.all(axis=(2, 3))
    complete = valid.all(1)
    assert (int((~inside).sum()), int((~valid).sum()), int((~complete).sum())) == (133, 52, 7)
    path = bind(OUT/"cache.npz", lock["refs"]["cache.npz"])
    assert digest(path) == meta["data"]
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"][1149:], token)
        np.testing.assert_array_equal(z["complete"][1149:], complete)
    return token, complete


def calibrate(prob, curve):
    """Piecewise-linear interpolation, clipped outside signed isotonic knots."""
    x, y = (np.asarray(curve[k], dtype=float) for k in ("x", "y"))
    assert len(x) == len(y) >= 1 and (np.diff(x) > 0).all() and (np.diff(y) >= 0).all()
    assert 0. <= y[0] <= y[-1] <= 1.
    raw = np.clip(prob, x[0], x[-1])
    if len(x) == 1:
        risk = np.full_like(raw, y[0])
    else:
        i = np.clip(np.searchsorted(x, raw, side="right")-1, 0, len(x)-2)
        risk = y[i] + (raw-x[i])*((y[i+1]-y[i])/(x[i+1]-x[i]))
        risk[raw == x[-1]] = y[-1]
    risk[:, 0] = 0.
    return risk


def enumerate_bank(immediate, future, cost, allowed):
    """Flatten all 150 branches for selection, independently recheck 25 action gains."""
    n = len(cost)
    assert future.shape == (n, 25, 6) and immediate.shape == allowed.shape == (n, 25)
    assert allowed[:, 0].all()
    branch = immediate[:, :, None]*future - cost[:, :, None]
    assert np.isfinite(branch).all()
    origin = np.max(branch[:, 0], axis=1)
    gain = np.max(branch, axis=2) - origin[:, None]
    masked = np.where(allowed[:, :, None], branch, -np.inf).reshape(n, 150)
    best = np.argmax(masked, axis=1) // 6
    margin = np.max(masked, axis=1) - origin
    np.testing.assert_array_equal(margin, gain[np.arange(n), best])
    assert (margin >= 0).all()
    return best, margin, gain


def verify_panel(suffix, token, complete, lock, old_cut):
    folder, prior, earlier = OUT/suffix, CF/suffix, ADV/suffix
    for directory in (prior, earlier):
        archive = read(bind(directory.parent/"MANIFEST.json" if suffix else directory/"MANIFEST.json"))
        for file in ("issued.json", "predicted.npz"):
            path = directory/file
            bind(path, archive[path.relative_to(ROOT).as_posix()])
    old, packet = read(prior/"issued.json"), read(folder/"issued.json")
    assert set(packet["arms"]) == set(old["arms"]) | set(ARMS)
    assert list(old["rows"]) == list(packet["rows"]) == list(token)
    assert packet["fallback"] == token[~complete].tolist()
    assert packet["refs"]["predicted.npz"] == digest(folder/"predicted.npz")
    rows = list(packet["rows"].values())
    for row, before in zip(rows, old["rows"].values(), strict=True):
        assert all(row[k] == before[k] for k in ("paths", "source", "stage", "panel", "fold"))
        assert all(row["choices"][k] == before["choices"][k] for k in old["arms"])
        assert set(row["choices"]) == set(packet["arms"])
    def actions(key):
        a = np.asarray([r["choices"][key]["action"] for r in rows])
        assert a.dtype.kind in "iu" and ((a >= 0) & (a < 25)).all()
        return a
    history, cf = actions("history"), actions("cf")
    labels = np.asarray([r["panel"] for r in rows])
    xy = np.asarray([r["paths"] for r in rows], dtype=float)[..., :2]
    assert xy.shape == (len(rows), 25, 8, 2)
    d = np.hypot(*(xy-xy[:, :1]).transpose(3, 0, 1, 2))
    cost = .006*d.sum(2)/8 + .004*d[:, :, 7]
    with np.load(prior/"predicted.npz", allow_pickle=False) as c, \
            np.load(earlier/"predicted.npz", allow_pickle=False) as a:
        for z in (c, a):
            np.testing.assert_array_equal(z["token"], token)
        wa, student = a["wa_risk"], a["joint_risk"]
        now, future = c["cf_now"].astype(float), c["cf_future_metrics"][..., 0].astype(float)
        assert wa.shape == student.shape == (len(rows), 25, 4)
        assert all(((p >= 0) & (p <= 1)).all() for p in (wa, student, now, future))
        np.testing.assert_array_equal(np.maximum(wa, student), c["risk"])
        np.testing.assert_array_equal(now[:, :, None]*future, c["cf_joint"])
    other = (student <= .05).all(2) & (wa[:, :, [0, 2, 3]] <= .05).all(2)
    initial = other & (wa[:, :, 1] <= .05)
    initial[:, 0] = True
    choice, gain, _ = enumerate_bank(now, future, cost, initial)
    np.testing.assert_array_equal(cf, np.where(history != 0, history, np.where(gain > old_cut, choice, 0)))
    free = (cf == 0) & complete
    results = {}
    with np.load(folder/"predicted.npz", allow_pickle=False) as z:
        for key, expected in (("token", token), ("complete", complete), ("cf", cf)):
            np.testing.assert_array_equal(z[key], expected)
        for name in ARMS:
            pred = z[name+"_forecast"]
            assert pred.shape == (len(rows), 25, WIDTH+3)
            assert np.isnan(pred[~complete]).all()
            p = pred[complete]
            assert ((p >= 0.) & (p <= 1.)).all()
            for block in np.split(p[:, :, :WIDTH], [4, 6, 8, 10, 14], axis=2):
                np.testing.assert_allclose(block.sum(2), 1., atol=3.e-7, rtol=0.)
            road = np.full(cost.shape, np.nan)
            road[complete] = calibrate(p[:, :, WIDTH+1], lock["curves"][name])
            err_risk = compare(road, z[name+"_risk"])
            allow = other & (road <= .05)
            allow[:, 0] = complete
            np.testing.assert_array_equal(allow, z[name+"_allowed"])
            value = (now[complete]+p[:, :, WIDTH])/2.
            winner, advantage, utility = enumerate_bank(value, future[complete], cost[complete], allow[complete])
            expected = np.full(cost.shape, np.nan)
            expected[complete] = utility
            err_gain = compare(expected, z[name+"_utility"])
            def signed_at(cut):
                expected = cf.copy()
                expected[complete] = np.where(free[complete] & (advantage > cut), winner, cf[complete])
                return expected
            cut = lock["cuts"][name]
            picked, legacy = signed_at(cut), signed_at(old_cut)
            np.testing.assert_array_equal(picked, actions(name))
            np.testing.assert_array_equal(legacy, z[name+"_old"])
            changed = picked != cf
            assert not changed[~free].any() and allow[changed, picked[changed]].all()
            counts = dict(threshold=cut, free=int(free.sum()), changed=int(changed.sum()),
                          eligible=int((free & allow[:, 1:].any(1)).sum()),
                          old_threshold_changes=int((legacy != cf).sum()))
            assert packet["gate"][name] == counts
            results[name] = dict(**counts, feasible_alternatives=int(allow[:, 1:].sum()),
                                 max_utility_error=err_gain, max_calibration_error=err_risk,
                                 changed_by_panel={label: int(changed[labels == label].sum())
                                                   for label in ("hard", "regular", "shard")})
    return dict(windows=len(rows), checks=len(rows)*len(ARMS), nonzero_cf=int((cf != 0).sum()),
                fallback=int((~complete).sum()), complete=int(complete.sum()), arms=results)


def main():
    if not __debug__:
        raise RuntimeError("This verifier requires assertions enabled")
    signed = read(bind(OUT/"signatures.json"))
    for key in ("locked.json", "issued.json", "panel/issued.json", "predicted.npz", "panel/predicted.npz"):
        bind(OUT/key, signed[key])
    lock = read(OUT/"locked.json")
    assert lock["sizes"] == [4, 2, 2, 2, 4, 8] and set(lock["cuts"]) == set(ARMS)
    assert lock["primary"] == "B8_memory"
    old_cut = read(bind(CF/"locked.json", lock["refs"]["../failure70-v1/locked.json"]))["cuts"]["cf"]
    token, complete = domain(lock)
    assert len(set(token)) == len(token) == 1002
    parts = {name: verify_panel(suffix, token[sl], complete[sl], lock, old_cut)
             for name, suffix, sl in (("main", "", slice(708)), ("panel", "panel", slice(708, None)))}
    checks = sum(part["checks"] for part in parts.values())
    assert checks == 6012
    for key, expected in REFS.items():
        assert digest(OUT/key) == expected, key
    report = dict(source=digest(Path(__file__)), signatures=digest(OUT/"signatures.json"),
                  refs=REFS, windows=len(token), checks=checks, old_threshold_checks=checks,
                  fallback_windows=int((~complete).sum()), enumerated_branches=int(complete.sum())*6*25*6,
                  cf_checks=len(token), old_threshold=old_cut, mismatches=0, parts=parts,
                  scope="CPU reconstruction from signed ensemble probabilities, frozen CF and ADV outputs. "
                        "Exhaustive for the local 25 x 6 predicted objective, subject to feasibility, threshold, "
                        "cf anchors and coverage. No model refit, future labels, native scores or global policy claim.")
    dst = OUT/"decisions_check.json"
    if dst.exists():
        assert read(dst) == report
    else:
        with dst.open("x", encoding="utf-8") as f:
            json.dump(report, f, allow_nan=False, indent=2)
            f.write("\n")
    print("Verified", checks, "signed actions and", checks, "old-threshold actions,",
          report["fallback_windows"], "fallback windows, zero mismatches")


if __name__ == "__main__":
    main()
