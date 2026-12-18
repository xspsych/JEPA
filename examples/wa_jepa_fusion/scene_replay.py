"""Issue a complete latent posterior before either native WA output and score it after issue."""
import json
import os

import numpy as np

from scene_io import ROOT, OUT, decode, digest, extract, file_for, log_frames, rows, setup
from scene_state import (State, camera_basis, contiguous, fit_dynamics, fit_occupancy,
                         observe_file, vehicle_events)

H = 8
TASK_STEPS = (1, 4, 8)


def load(row):
    return observe_file(file_for(row))


def record(path, payload):
    data = json.dumps(payload, allow_nan=False, indent=1).encode()
    if path.is_file() and path.read_bytes() != data:
        raise ValueError(f"Different immutable record at {path}")
    temp = path.with_suffix(".pending")
    temp.write_bytes(data)
    os.replace(temp, path)


def save_arrays(path, **arrays):
    temp = path.with_suffix(".pending")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    if path.exists() and digest(path) != digest(temp):
        temp.unlink()
        raise ValueError(f"Different frozen arrays at {path}")
    os.replace(temp, path)
    return digest(path)


def freeze(train):
    model, pairs = fit_dynamics(train, load)
    occupancy = fit_occupancy([load(r).features() for r in train],
        [vehicle_events(log_frames(r["log"])[r["index"]]) for r in train], model.center.scene.shape)
    parameters = save_arrays(ROOT / "parameters.npz", center=model.center.scene, driving_center=model.center.drive,
        decay=model.decay, process=model.process, sensor=model.sensor, occupancy_mean=occupancy.mean,
        coef=occupancy.coef, intercept=occupancy.intercept, norms=occupancy.norms, prevalence=occupancy.prevalence)
    version = {"parameters_sha256": parameters, "encoder": json.loads((ROOT/"encoder.json").read_text())["checkpoint"],
               "train_tokens": [r["token"] for r in train], "training_transitions": pairs,
               "future_input": "fixed navigation command; no low-level intervention",
               "root": "condition on first measured tensor; mean=y0, variance=R",
               "time": "recorded frame index, nominal 0.5 s", "horizon_frames": H,
               "native_readout": "seed 1 at posterior mean",
               "state_order": "4-view orthonormal sum/contrasts of [camera,time,y,x,channel], 12 poses then 4 dynamics",
               "covariance": "one shared variance for each camera basis block; one per driving scalar",
               "tasks": ["front vehicle", "rear vehicle", "left vehicle", "right vehicle"]}
    record(ROOT/"version.json", version)
    return model, occupancy, digest(ROOT/"version.json")


def occupancy_forecast(model, head, state, variance):
    result = {}
    for step in TASK_STEPS:
        predicted = model.center.affine(state, model.decay**step)
        result[str(step)] = head.probability(predicted.features(), model.covariance(variance, step, step)).tolist()
    return result


def issue(test, model, head, version):
    net, _ = setup()
    net.flow_inference_seed = 1
    state_dir = ROOT / "issued"
    state_dir.mkdir(exist_ok=True)
    publications = []
    previous = None
    for i, row in enumerate(test):
        y = load(row)
        linked = contiguous(previous, row)
        if linked:
            prior, pv = model.predict(state, variance)
            state, variance = model.update(state, variance, y)
        else:
            root = i
            state, variance = y, model.sensor.copy()
            prior, pv = state, variance
        raw_scene = camera_basis(y.scene)
        native_raw, raw_plan = decode(net, raw_scene, y.drive, row["cmd"])
        with np.load(OUT/"joint"/(row["token"]+".npz")) as archived:
            if not np.allclose(raw_plan, archived["paths"][0], atol=1e-5, rtol=0):
                raise ValueError(f"Native seed 1 control mismatch at {row['token']}")
        if linked:
            native_scene, plan = decode(net, camera_basis(state.scene), state.drive, row["cmd"])
        else:
            native_scene, plan = native_raw, raw_plan
        name = row["token"]+".npz"
        state_digest = save_arrays(state_dir/name, mean=state.scene, driving_mean=state.drive,
            variance=variance, native_future_scene=native_scene, plan=plan)
        publications.append(dict(token=row["token"], time=row["timestamp"], root=root, cmd=row["cmd"],
            posterior_file=name, sha256=state_digest, observation_sha256=digest(file_for(row)),
            parent=test[i-1]["token"] if linked else None, plan=plan.tolist(), raw_plan=raw_plan.tolist(),
            future_scene_shape=list(native_scene.shape),
            native_scene_change=float(np.sqrt(np.mean((native_scene-native_raw)**2, dtype=float))),
            occupancy=occupancy_forecast(model, head, state, variance),
            raw_occupancy=occupancy_forecast(model, head, y, model.sensor),
            prior_occupancy=occupancy_forecast(model, head, prior, pv)))
        previous = row
        if (i+1)%10 == 0:
            print("Issued full-scene posteriors", i+1, flush=True)
    record(ROOT/"publications.json", {"version":version, "entries":publications})


def open_state(entry):
    path = ROOT/"issued"/entry["posterior_file"]
    with np.load(path) as f:
        return State(f["mean"], f["driving_mean"]), f["variance"]


def condition_from_root(model, ancestor, variance, observations):
    """Direct multivariate Gaussian conditioning without calling the online filter."""
    n = len(observations)
    times = range(1, n+1)
    kernel = np.stack([[model.covariance(variance, i, j) for j in times] for i in times])
    system = kernel.transpose(2, 0, 1).copy()
    for i in range(n):
        system[:, i, i] += model.sensor
    cross = kernel[-1].T
    gains = np.linalg.solve(system, cross[:, :, None])[:, :, 0]
    mu = model.center.affine(ancestor, model.decay**n)
    for i, y in enumerate(observations, 1):
        expected = model.center.affine(ancestor, model.decay**i)
        residual = y.diff(expected)
        mu.scene += gains[:4, i-1, None, None, None, None]*residual.scene
        mu.drive += gains[4:, i-1]*residual.drive
    return mu, kernel[-1,-1] - (cross*gains).sum(1), system


def check_law(errors, i, j):
    if not np.all(np.isfinite(errors)) or np.max(errors) > 1e-8:
        raise ValueError(f"Full latent conditional law differs at {i}, {j}: {errors}")


def verify(test, entries, model):
    worst = np.zeros(3)
    pairs = 0
    covariance_blocks = 0
    rejected = False
    for j, entry in enumerate(entries):
        actual, av = open_state(entry)
        if digest(ROOT/"issued"/entry["posterior_file"]) != entry["sha256"]:
            raise ValueError("Posterior/readout digest mismatch")
        for i in range(max(entry["root"], j-H+1), j):
            ancestor, variance = open_state(entries[i])
            obs = [load(r) for r in test[i+1:j+1]]
            mu, _, system = condition_from_root(model, ancestor, variance, obs)
            n = j-i
            err_scene = float(np.max(np.abs(actual.scene-mu.scene)))
            err_drive = float(np.max(np.abs(actual.drive-mu.drive)))
            err_cov = 0.
            # Every remaining pair of future time indices, including the current state.
            # In this invertible basis these 20 blocks specify the full joint covariance.
            cache = [np.stack([model.covariance(variance, t+n, s) for s in range(1,n+1)]).T
                     for t in range(H-n+1)]
            solved = [np.linalg.solve(system, c[:, :, None])[:, :, 0] for c in cache]
            for s in range(H-n+1):
                for t in range(s, H-n+1):
                    expected = model.covariance(variance, n+s, n+t) - (cache[s]*solved[t]).sum(1)
                    err_cov = max(err_cov, float(np.abs(model.covariance(av,s,t)-expected).max()))
                    covariance_blocks += 1
            worst = np.maximum(worst,[err_scene,err_drive,err_cov])
            check_law(worst, i, j)
            if not rejected:
                # A geometry-only audit would accept this corruption of one visual coordinate.
                try:
                    check_law([abs(actual.scene.flat[0]+.02-mu.scene.flat[0]),err_drive,err_cov], i, j)
                except ValueError:
                    rejected = True
            pairs += 1
    if not pairs or not rejected:
        raise ValueError("Missing overlap checks or failed non-ego perturbation control")
    return dict(pairs=pairs, covariance_time_pairs=covariance_blocks,
                max_scene_mean_error=worst[0], max_driving_mean_error=worst[1],
                max_joint_covariance_error=worst[2], detects_visual_perturbation=rejected)


def evaluate(test, model, head):
    entries = json.loads((ROOT/"publications.json").read_text())["entries"]
    closure = verify(test, entries, model)
    vision, plans, changes, updated = [], [], [], []
    briers = {arm: [] for arm in ("occupancy", "raw_occupancy", "prior_occupancy", "train_prevalence")}
    event_counts = []
    for i, (entry, row) in enumerate(zip(entries,test)):
        if row["token"] != entry["token"]:
            raise ValueError("Issue order changed")
        frames = log_frames(row["log"])
        events = np.array([vehicle_events(frames[row["index"]+h]) for h in TASK_STEPS])
        event_counts.append(events)
        for arm, scores in briers.items():
            pred = head.prevalence if arm == "train_prevalence" else [entry[arm][str(h)] for h in TASK_STEPS]
            scores.append((pred-events)**2)
        with np.load(OUT/"outcomes/final"/(row["token"]+".npz")) as truth:
            target = truth["target"][:, :2]
        plans.append([np.linalg.norm(np.array(entry[name])[:,:2]-target,axis=-1).mean()
                      for name in ("raw_plan", "plan")])
        if entry["parent"] is not None:
            updated.append(i)
            changes.append(entry["native_scene_change"])
            previous, pv = open_state(entries[i-1])
            predicted, _ = model.predict(previous, pv)
            last, truth = load(test[i-1]), load(row)
            vision.append([float(np.mean((x.scene-truth.scene)**2)) for x in (last,predicted)])
    return dict(closure=closure, windows=len(entries), drives=len({r["physical"] for r in test}),
        consecutive_updates=len(updated), raw_and_filtered_4s_ADE_m=np.mean(plans,axis=0).tolist(),
        next_context_rmse_persistence_and_model=np.sqrt(np.mean(vision, axis=0)).tolist(),
        changed_native_future_scene=sum(x>0 for x in changes), mean_native_scene_token_rms_change=np.mean(changes),
        occupancy_order=["front","rear","left","right"], frame_horizons=list(TASK_STEPS),
        occupancy_positive_counts=np.sum(event_counts,axis=0).tolist(),
        occupancy_brier={k:{"overall":float(np.mean(v)), "by_horizon_and_event":np.mean(v, axis=0).tolist(),
                            "updated_windows":float(np.mean(np.array(v)[updated]))} for k,v in briers.items()},
        state_shape=list(model.center.scene.shape), driving_dimensions=len(model.center.drive),
        real_initial_tv=None, real_joint_step_tv=None, version=digest(ROOT/"version.json"),
        publications_sha256=digest(ROOT/"publications.json"))


def run():
    if not (ROOT/"encoder.json").exists():
        extract()
    panel = rows()
    for r in panel:
        with np.load(file_for(r)) as f:
            r["cmd"] = int(f["command"])
    train = [r for r in panel if r["role"]=="train"]
    test = [r for r in panel if r["role"]=="final"]
    if {r["physical"] for r in train} & {r["physical"] for r in test}:
        raise ValueError("Physical-drive leakage")
    model, head, version = freeze(train)
    publication = ROOT/"publications.json"
    if publication.exists():
        saved = json.loads(publication.read_text())
        if (saved["version"] != version or [e["token"] for e in saved["entries"]] != [r["token"] for r in test]
                or any(digest(file_for(r)) != e["observation_sha256"] for r,e in zip(test,saved["entries"]))):
            raise ValueError("Existing full-state publications have a different model, cohort or observations")
    else:
        issue(test, model, head, version)
    metrics = evaluate(test, model, head)
    record(ROOT/"results.json", metrics)
    print(json.dumps(metrics, indent=1), flush=True)


if __name__ == "__main__":
    run()
