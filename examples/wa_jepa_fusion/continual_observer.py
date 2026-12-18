"""Fit a common observer on L1 and check its sealed forecasts on later camera streams."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os

import numpy as np

from continual_inputs import RUN, SCHEDULE, digest, log_frames, save
from scene_innovation import fit_feedback
from scene_io import native
from scene_state import GaussianModel, State, camera_basis, contiguous, fit_dynamics
from scene_two_innovations import TwoLagFilter
from scene_two_lag_audit import conditional_law, real_means
from scene_two_lag_stability import observer_radius


PARAMS = RUN / "common-observer.npz"
HORIZONS = (1, 4, 8)


def stream(entry, end_index=None):
    frames = log_frames(entry)
    if end_index is not None:
        frames = frames[:end_index+1]
    poses = native.poses(frames)
    for i in range(3, len(frames)):
        f = frames[i]
        history = frames[i-3:i+1]
        if any(not 400000 < b["timestamp"]-a["timestamp"] < 550000 for a,b in zip(history, history[1:])):
            continue
        yield dict(log=entry["log"], index=i, timestamp=int(f["timestamp"]), token=f["token"],
                   cmd=int(np.argmax(f["driving_command"])), drive=np.r_[native.relative(poses[i-3:i+1], poses[i]).ravel(),
                   np.asarray(f["ego_dynamic_state"], dtype=np.float32)].astype(float))


@lru_cache(maxsize=3)
def visual(token):
    return camera_basis(np.load(RUN / "observations" / (token + ".npy")).astype(float))


def measure(row):
    # fit_dynamics uses its first measurement as a running sum. Return independently owned arrays.
    return State(visual(row["token"]).copy(), row["drive"].copy())


def fit(entry):
    rows = list(stream(entry))
    if entry["id"] != "L1":
        raise ValueError("Only the registered first recording may initialize the common model")
    if (RUN / "common-observer.json").exists():
        prior = json.loads((RUN / "common-observer.json").read_bytes())
        if prior["log_sha256"] != entry["sha256"] or prior["cutoff"] != rows[-1]["timestamp"]:
            raise ValueError("Common initialization inputs changed")
        return load()
    base, pairs = fit_dynamics(rows, measure)
    one, targets = fit_feedback(base, rows, measure)
    first = TwoLagFilter(base, one.feedback, np.zeros_like(one.feedback))
    xx, xy = np.zeros((2, len(one.feedback)))
    previous = None
    count = 0
    for r in rows:
        y = measure(r)
        if contiguous(previous, r):
            if age >= 2:
                err = y.diff(first.forecast_mean(b, 1))
                xx += b.previous.products(b.previous)
                xy += b.previous.products(err)
                count += 1
            b = first.observe(b, y)
            age += 1
        else:
            b, age = first.start(y), 0
        previous = r
    model = TwoLagFilter(base, one.feedback.copy(), xy/(xx+np.maximum(.01*xx, 1e-9)))
    bad = observer_radius(model) >= 1
    # Stable zero-innovation fallback applied independently to any affected coordinate group.
    model.feedback[bad] = model.second[bad] = 0
    radii = observer_radius(model)
    if not np.isfinite(radii).all() or radii.max() >= 1:
        raise ValueError("Invalid common observer")
    tmp = PARAMS.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, center=base.center.scene, drive=base.center.drive, a=base.decay, q=base.process,
                 r=base.sensor, b=model.feedback, c=model.second)
    os.replace(tmp, PARAMS)
    info = dict(schedule=digest(SCHEDULE), package=digest(PARAMS), log=entry["log"], log_sha256=entry["sha256"],
                cutoff=rows[-1]["timestamp"], observations=len(rows), pairs=pairs, triples=len(targets),
                second_lag_targets=count, stability_fallback_groups=np.flatnonzero(bad).tolist(),
                maximum_observer_radius=float(radii.max()), vision_dimensions=base.center.scene.size,
                driving_dimensions=base.center.drive.size)
    save(RUN / "common-observer.json", info)
    print(info, flush=True)
    return model


def load():
    info = json.loads((RUN / "common-observer.json").read_bytes())
    if info["package"] != digest(PARAMS) or info["schedule"] != digest(SCHEDULE):
        raise ValueError("Changed common observer")
    with np.load(PARAMS) as p:
        return TwoLagFilter(GaussianModel(State(p["center"], p["drive"]), p["a"], p["q"], p["r"]), p["b"], p["c"])


def mse(error):
    return error.products(error)


def summary(values):
    avg = np.mean(values, axis=0)
    return dict(n=len(values), visual_rmse=float(np.sqrt(avg[:4].mean())),
                velocity_rmse_m_s=float(np.sqrt(avg[-4:-2].mean())),
                acceleration_rmse_m_s2=float(np.sqrt(avg[-2:].mean())))


def evaluate(model, entry, result_dir=None, version=None, compare_reset=False):
    result_dir = RUN / "observer" if result_dir is None else result_dir
    version = digest(PARAMS) if version is None else version
    origins = {o["frame"]: o for o in entry["origins"]}
    pending = defaultdict(list)
    groups = defaultdict(list)
    scores = {}
    checks = []
    prev = belief = None
    for row in stream(entry):
        idx = row["index"]
        y = measure(row)
        if contiguous(prev, row):
            older = belief
            belief = model.observe(belief, y)
            if not checks:
                gains, coef, cov, blocks = conditional_law(model, older.variance, 1, np.ones(20))
                checks.append(dict(coefficients=coef, covariance=cov, covariance_blocks=blocks,
                                   actual_full_tensor=real_means(model, older, belief, [y], gains)))
        else:
            for entries in pending.values():
                for token, *_ in entries:
                    scores[token]["_errors"].clear()
            pending.clear()
            older, belief = None, model.start(y)
        for token, h, predicted, held, earlier, var, reset in pending.pop(idx, []):
            err = y.diff(predicted)
            squares = mse(err)
            groups[f"updated_{h}"].append(squares)
            groups[f"hold_{h}"].append(mse(y.diff(held)))
            if reset is not None:
                groups[f"four_frame_reset_{h}"].append(mse(y.diff(reset)))
            if earlier is not None:
                groups[f"before_{h}"].append(mse(y.diff(earlier)))
                groups[f"after_matched_{h}"].append(squares)
            bound = 1.6448536269514722*np.sqrt(var)
            coverage = np.r_[(np.abs(err.scene) <= bound[:4,None,None,None,None]).mean(axis=(1,2,3,4)),
                             np.abs(err.drive) <= bound[4:]]
            state = scores[token]
            state["outcomes"][str(h)] = dict(target_us=row["timestamp"], target_token=row["token"],
                group_mse=squares.tolist(), coverage90=coverage.tolist(),
                group_marginal_nll=(.5*(np.log(2*np.pi*var)+squares/var)).tolist())
            state["_errors"][h] = err
            if h == HORIZONS[-1] and len(state["_errors"]) == len(HORIZONS):
                cov = state.pop("_cov")
                gram = np.stack([np.stack([state["_errors"][a].products(state["_errors"][b])
                        for b in HORIZONS]) for a in HORIZONS]).transpose(2,0,1)
                nll = .5*(len(HORIZONS)*np.log(2*np.pi) + np.linalg.slogdet(cov)[1] +
                          np.trace(np.linalg.solve(cov, gram),axis1=1,axis2=2))/len(HORIZONS)
                state["group_joint_nll_per_target"] = nll.tolist()
                state["_errors"].clear()
        if idx in origins:
            token = row["token"]
            fresh = model.start(y) if compare_reset else None
            noise = model.joint(belief.variance, max(HORIZONS))[2][np.array(HORIZONS)-1].transpose(1,0,2)
            cov = noise @ noise.swapaxes(1,2)
            scores[token] = dict(cutoff_us=row["timestamp"], outcomes={}, _errors={}, _cov=cov)
            for j,h in enumerate(HORIZONS):
                prior = model.forecast_mean(older,h+1) if older is not None else None
                reset = model.forecast_mean(fresh,h) if fresh is not None else None
                pending[idx+h].append((token, h, model.forecast_mean(belief,h), y, prior, cov[:,j,j], reset))
        prev = row
    for state in scores.values():
        state.pop("_cov", None)
        state.pop("_errors", None)
    if not checks or max(checks[0]["coefficients"], checks[0]["covariance"],
                         *checks[0]["actual_full_tensor"]) > 1e-7:
        raise ValueError("Full-scene conditioning disagrees with recursive prediction")
    report = dict(log=entry["id"], package=version, origin_count=len(scores), closure_checks=checks,
                  censor_count=sum(len(HORIZONS)-len(s["outcomes"]) for s in scores.values()),
                  metrics={k:summary(v) for k,v in groups.items()}, real_kernel_error=None, real_initial_error=None)
    joint = [s["group_joint_nll_per_target"] for s in scores.values() if "group_joint_nll_per_target" in s]
    report["complete_joint_windows"] = len(joint)
    report["equal_group_joint_nll_per_target"] = float(np.mean(joint)) if joint else None
    report["coverage90_by_horizon"] = {
        str(h):np.mean([s["outcomes"][str(h)]["coverage90"] for s in scores.values()
                       if str(h) in s["outcomes"]], axis=0).tolist()
        for h in HORIZONS if any(str(h) in s["outcomes"] for s in scores.values())}
    save(result_dir / (entry["id"]+"-receipts.json"), scores)
    save(result_dir / (entry["id"]+".json"), report)
    print(entry["id"], "matched", report["metrics"].get("after_matched_1"), "censored", report["censor_count"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit","evaluate"])
    parser.add_argument("logs", nargs="*")
    parser.add_argument("--compare-reset", action="store_true")
    args = parser.parse_args()
    schedule = json.loads(SCHEDULE.read_bytes())["log_order"]
    if args.stage == "fit":
        fit(schedule[0])
    else:
        model = load()
        for entry in schedule[1:]:
            if not args.logs or entry["id"] in args.logs:
                evaluate(model, entry, compare_reset=args.compare_reset)
