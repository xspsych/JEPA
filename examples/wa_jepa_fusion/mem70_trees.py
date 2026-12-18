"""Exploratory tree readouts for memory features. NAVTrain only. No action selection."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

import mem70_eval as ev
import mem70_train as train
from mem70_train import OUT, CF, GS, V3, mw, sha, read, save


DEST = OUT / "trees.json"
ARMS = (*mw.POLICY, *mw.DIAGNOSTIC)
CONFIG = dict(n_estimators=96, max_depth=12, min_samples_leaf=50, max_features=32,
              n_jobs=4, random_state=481)
PRIOR_WEIGHT = .01
PAIRS = [*ev.PAIRS, *[(v + "_shuffle", v + "_memory") for v in mw.VIEWS]]


def target_data(token, split, drive):
    # Only the 1149 NAVTrain windows enter this function. No challenge labels or outcomes.
    hard = np.empty((len(token), 25, 4))
    q = np.empty((len(token), 25))
    for part in ("fit", "cal", "test"):
        cohort = train.cohort(part)
        idx = np.flatnonzero(split == part)
        np.testing.assert_array_equal(cohort["token"], token[idx])
        np.testing.assert_array_equal(cohort["drive"], drive[idx])
        hard[idx], q[idx] = cohort["hard"], cohort["q"]
    encoded, y, mask = train.build_targets(token, np.arange(len(token)), hard, q)
    # Keep only the six distributions. Exclude immediate value and both change labels.
    return encoded[..., :mw.WIDTH], y, mask


def predictions(data, permutation, arm, selected, held, targets, prior):
    scene, motion, road = mw.design(data, arm, np.arange(len(permutation)), permutation)
    shared = np.broadcast_to(scene[:, None, :], (*motion.shape[:2], scene.shape[1]))
    x = np.concatenate((shared, motion, road), axis=2)
    fit = x[selected]
    # Only fitting observations determine the columns to remove.
    active = fit.std(axis=0, dtype=np.float64) > 1.e-6
    assert active.sum() >= CONFIG["max_features"]
    model = ExtraTreesRegressor(**CONFIG)
    model.fit(fit[:, active], targets)
    pred = model.predict(x[held].reshape(-1, x.shape[-1])[:, active])
    pred = (1. - PRIOR_WEIGHT) * pred + PRIOR_WEIGHT * prior
    return pred.reshape(int(held.sum()), 25, mw.WIDTH), int(active.sum())


def split_report(probs, y, mask, drive):
    metrics = {}
    losses = {}
    for arm, p in probs.items():
        losses[arm] = ev.loss(p, y, mask)
        metrics[arm] = ev.score(losses[arm], drive)
    paired = {}
    for old, new in PAIRS:
        gain = ev.score(losses[old] - losses[new], drive)
        for key in ("nll", "brier"):
            x = np.array([d[key] for d in gain["per_drive"].values()])
            gain[key + "_drive_wins"] = (x > 0.).sum(0).tolist()
            gain[key + "_drive_ties"] = (x == 0.).sum(0).tolist()
            gain[key + "_direction"] = ["improved" if v > 0 else "worse" if v < 0 else "tie"
                                        for v in gain[key]]
        gain["drive_wins"] = gain["nll_drive_wins"]
        paired[new + "_vs_" + old] = gain
    return dict(windows=len(y), drives={str(k): int((drive == k).sum()) for k in np.unique(drive)},
                metrics=metrics, paired=paired)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    start = perf_counter()
    token, split, drive = train.get_rows()
    fit, cal, test = [split == k for k in ("fit", "cal", "test")]
    assert [int(m.sum()) for m in (fit, cal, test)] == [791, 175, 183]
    assert len(ARMS) == len(set(ARMS)) == 14 and len(mw.TASKS) == 6
    data, params = train.inputs(token, np.flatnonzero(fit))
    with np.load(OUT / "norm.npz", allow_pickle=False) as z:
        assert set(params) == set(z.files)
        for k, v in params.items():
            np.testing.assert_array_equal(z[k], v, strict=True)
    perm = train.shuffle_indices(drive)
    assert np.all(drive[perm] == drive) and not np.any(perm == np.arange(len(token)))
    encoded, y, mask = target_data(token, split, drive)
    common = mask.all(2)
    selected = fit[:, None] & common
    hold = cal | test
    assert common[hold].all() and not selected[hold].any()
    target = encoded[selected].astype(float)
    prior = target.mean(0)
    counts = selected.sum(1)
    refs = train.digest([OUT / f for f in ("PROTOCOL.md", "cache.npz", "cache.json", "norm.npz", "locked.json")] +
                        [GS / "roster.json", CF / "states.npz", CF / "states.json", V3 / "labels.json",
                         Path(mw.__file__), Path(train.__file__), Path(ev.__file__),
                         *[Path(__file__).with_name(k + ".py") for k in
                           ("suff70_data", "mem70_cache", "roadfix_train", "suff70_sensitivity")]])
    locked = read(OUT / "locked.json")
    assert set(locked["records"]) == set(ARMS)
    for name in refs.keys() & locked["refs"].keys():
        assert refs[name] == locked["refs"][name], name
    result = dict(source=sha(Path(__file__)), refs=refs, sklearn=sklearn.__version__,
                  tasks=mw.TASKS, sizes=mw.SIZES, arms=ARMS, settings=CONFIG, prior_weight=PRIOR_WEIGHT,
                  fit_prior=prior.tolist(), train_windows=int((counts > 0).sum()),
                  train_complete_windows=int((counts == 25).sum()), train_pairs=int(selected.sum()),
                  fit_drives={str(d): int(counts[drive == d].sum()) for d in np.unique(drive[fit])},
                  active_columns={},
                  scope=["Post-hoc diagnostic on NAVTrain. No Hard labels, selection, or model tuning.",
                         "Train only on fitting candidates with valid labels for all six tasks.",
                         "Same fit normalization and structured inputs as the neural readouts.",
                         "Repeat each scene vector for its 25 candidates, append motion and road, drop fit constants.",
                         "Each tree predicts all class probabilities, shrunk 1% toward the pooled fit prior.",
                         "Score each task across candidates per window, then windows per drive, then equal drives.",
                         "NLL in nats with 1e-12 floor. Multiclass Brier is the sum over classes. Lower is better.",
                         "Each new_vs_old delta equals old minus new. Positive values favor new.",
                         "test is the 3 held drives. six pools cal and test for sensitivity only."])
    forecasts = {}
    for arm in ARMS:
        forecasts[arm], nfeatures = predictions(data, perm, arm, selected, hold, target, prior)
        result["active_columns"][arm] = nfeatures
        print(arm, nfeatures, round(perf_counter() - start, 2), flush=True)
    forecasts["prior"] = np.broadcast_to(prior, next(iter(forecasts.values())).shape)
    for name, s in (("test", test), ("cal", cal), ("six", hold)):
        result[name] = split_report({k: p[s[hold]] for k, p in forecasts.items()}, y[s], mask[s], drive[s])
        for view in ("B8", "C8"):
            for left, right in (("static", "memory"), ("memory", "history"), ("shuffle", "history")):
                key = f"{view}_{right}_vs_{view}_{left}"
                r = result[name]["paired"][key]
                print(name, key, np.round(r["nll"], 5), r["drive_wins"], flush=True)
    train.verify(refs)
    save(DEST, result)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
