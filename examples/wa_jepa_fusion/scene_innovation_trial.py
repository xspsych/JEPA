"""Train once, issue both scene laws on the same observations, and settle against reality."""
import argparse
import json
from pathlib import Path

import numpy as np

from policy import select
from scene_checks import model_from_issue
from scene_innovation import Belief, InnovationFilter, fit_feedback
from scene_io import OUT, ROOT, decode, digest, encode_context, file_for, log_frames, native, picture, rows, setup, torch
from scene_reality import RECEIPTS, target_hist
from scene_replay import H, TASK_STEPS, load, open_state, record, save_arrays
from scene_state import Occupancy, State, camera_basis, contiguous, vehicle_events

DEST = OUT/"scene-innovation-v1"


def read(path):
    return json.loads(path.read_text())


def panel():
    records = rows()
    for r in records:
        with np.load(file_for(r)) as f:
            if str(f["token"]) != r["token"]:
                raise ValueError("Observation-token mismatch")
            r["cmd"] = int(f["command"])
        r["cohort"] = f"shadow{r['shard']}" if r["role"]=="shadow" else r["role"]
    drives = {}
    for r in records:
        if drives.setdefault(r["physical"], r["cohort"]) != r["cohort"]:
            raise ValueError("Physical drive used in multiple cohorts")
    return records


def occupancy_head():
    with np.load(ROOT/"parameters.npz") as f:
        return Occupancy(*(f[k] for k in ("occupancy_mean","coef","intercept","norms","prevalence")))


def restore(entry):
    with np.load(DEST/"issued"/(entry["token"]+".npz")) as f:
        return Belief(State(f["scene"], f["drive"]), State(f["innovation"], f["drive_innovation"]), f["variance"])


def fit_and_issue():
    records = panel()
    train = [r for r in records if r["role"]=="train"]
    baseline = read(ROOT/"version.json")
    if digest(ROOT/"parameters.npz") != baseline["parameters_sha256"] or [r["token"] for r in train] != baseline["train_tokens"]:
        raise ValueError("The frozen training cohort or base parameters changed")
    model, training_targets = fit_feedback(model_from_issue(), train, load)
    head = occupancy_head()
    folder = DEST/"issued"
    folder.mkdir(parents=True, exist_ok=True)
    version = dict(base_version_sha256=digest(ROOT/"version.json"), model_code=digest(Path(__file__).with_name("scene_innovation.py")),
                   feedback=model.feedback.tolist(), fit_targets=training_targets, train_drives=len({r["physical"] for r in train}),
                   ridge="0.01 * innovation second moment, floor 1e-9", horizon=H,
                   primary="paired next full context after at least one observed innovation",
                   controls=["zero feedback (v1)", "matched unchanged-command disjoint 2s and 4s clips",
                             "same frozen sector occupancy head", "same frozen four-plan selector"],
                   uncertainty="empirical outcomes only; real initial and transition TV bounds unknown")
    record(DEST/"version.json", version)
    entries = []
    previous = None
    for row in (r for r in records if r["role"]!="train"):
        measurement = load(row)
        if contiguous(previous,row):
            belief = model.observe(belief,measurement)
        else:
            root = len(entries)
            belief = model.start(measurement)
        _, noise, _ = model.joint(belief.variance,H)
        events = {}
        for step in TASK_STEPS:
            predicted = model.forecast_mean(belief,step)
            var = (noise[step,:,0]**2).sum(axis=-1)
            events[str(step)] = head.probability(predicted.features(),var).tolist()
        checksum = save_arrays(folder/(row["token"]+".npz"), scene=belief.mean.scene,drive=belief.mean.drive,
                               innovation=belief.innovation.scene,drive_innovation=belief.innovation.drive,
                               variance=belief.variance)
        entries.append(dict(token=row["token"], physical=row["physical"], cohort=row["cohort"], root=root,
                            cutoff=row["timestamp"], cmd=row["cmd"], observation_sha256=digest(file_for(row)),
                            state_sha256=checksum, occupancy=events))
        previous = row
    record(DEST/"publications.json", {"version":digest(DEST/"version.json"),"entries":entries})
    print("Issued",len(entries),"states; visual feedback",model.feedback[:4].tolist(), flush=True)


def sealed():
    entries = read(DEST/"publications.json")
    if entries["version"] != digest(DEST/"version.json"):
        raise ValueError("Model signature mismatch")
    records = [r for r in panel() if r["role"]!="train"]
    if [r["token"] for r in records] != [e["token"] for e in entries["entries"]]:
        raise ValueError("Frozen issue order mismatch")
    version = read(DEST/"version.json")
    if version["base_version_sha256"] != digest(ROOT/"version.json") or digest(ROOT/"parameters.npz") != read(ROOT/"version.json")["parameters_sha256"]:
        raise ValueError("Base parameter signature mismatch")
    return InnovationFilter(model_from_issue(),np.array(version["feedback"])), list(zip(entries["entries"],records))


def decode_plans(net, pairs):
    prior = read(ROOT/"selected.json")
    if digest(ROOT/"selected.json") != read(ROOT/"checks.json")["selected_sha256"]:
        raise ValueError("Baseline selection digest mismatch")
    base_entries = {e["token"]:e for e in read(ROOT/"publications.json")["entries"]}
    old = {e["token"]:e for e in prior["entries"]}
    selector = read(OUT/"v2.json")
    outputs = []
    previous, last, same_prefix = None, 0, True
    for entry, r in pairs:
        token = r["token"]
        belief = restore(entry)
        original, _ = open_state(base_entries[token])
        if not contiguous(previous,r):
            previous, previous_sample, last, same_prefix = None, None, 0, True
        same_state = np.array_equal(belief.mean.scene,original.scene) and np.array_equal(belief.mean.drive,original.drive)
        with np.load(OUT/"joint"/(token+".npz")) as archive:
            ego = archive["ego"]
        if same_state and same_prefix:
            paths, choice = np.array(old[token]["paths"]),old[token]["index"]
        else:
            candidates, descriptors = [], []
            scene = camera_basis(belief.mean.scene)
            for seed in (1,2,3,4):
                net.flow_inference_seed = seed
                _, path, descriptor = decode(net,scene,belief.mean.drive,r["cmd"],with_descriptor=True)
                candidates.append(path)
                descriptors.append(descriptor)
            paths = np.stack(candidates)
            sample = dict(paths=paths, latent=np.stack(descriptors), status=belief.mean.drive[12:],cmd=r["cmd"],ego=ego)
            choice = select("fusion",selector,sample,previous_sample,last)
        outputs.append(dict(token=token, state_sha256=entry["state_sha256"], reused=same_state and same_prefix,
                            index=choice, paths=paths.tolist()))
        same_prefix = same_state and same_prefix and choice==old[token]["index"]
        previous, previous_sample, last = r, dict(paths=paths,ego=ego), choice
    record(DEST/"plans.json",dict(publications_sha256=digest(DEST/"publications.json"),
                                 selector=selector["hash"],entries=outputs))


@torch.inference_mode()
def reality():
    model, pairs = sealed()
    pairs = [(e,r) for e,r in pairs if r["role"]=="final"]
    net, _ = setup()
    decode_plans(net,pairs)
    print("Sealed native four-plan decisions",flush=True)
    native.picture = lambda rel: picture(RECEIPTS/rel)
    old_camera = read(ROOT/"camera_scores.json")
    old_targets = {(e["token"],e["step"]):e for e in old_camera["per_target"]}
    old = {e["token"]:e for e in read(ROOT/"publications.json")["entries"]}
    old_plans = {e["token"]:e for e in read(ROOT/"selected.json")["entries"]}
    new_plans = {e["token"]:e for e in read(DEST/"plans.json")["entries"]}
    details = []
    for entry,row in pairs:
        token = row["token"]
        belief = restore(entry)
        results = {}
        for h in TASK_STEPS:
            frames = log_frames(row["log"])[row["index"]+1:row["index"]+h+1]
            if any(int(np.argmax(f["driving_command"])) != row["cmd"] for f in frames):
                continue
            label = vehicle_events(frames[-1])
            brier = [(np.array(e["occupancy"][str(h)])-label)**2 for e in (old[token],entry)]
            result = {"brier":[v.tolist() for v in brier]}
            if h!=1:
                hist = target_hist(row,h)
                if hist[0]["timestamp"]<=row["timestamp"] or old_targets[token,h]["target"]!=hist[-1]["token"]:
                    raise ValueError("Camera target differs from the original disjoint clip")
                truth = camera_basis(encode_context(net,native.features(hist)).astype(float))
                pred = model.forecast_mean(belief,h)
                result["mse"] = [old_targets[token,h]["squared_errors"][1],float(np.mean((truth-pred.scene)**2))]
            results[str(h)] = result
        with np.load(OUT/"outcomes/final"/(token+".npz")) as f:
            target = f["target"][:,:2]
        plans = [np.array(e["paths"])[e["index"],:,:2] for e in (old_plans[token],new_plans[token])]
        ade = [float(np.linalg.norm(p-target,axis=1).mean()) for p in plans]
        details.append(dict(token=token,drive=row["physical"],horizons=results,ade=ade))
    metrics = {}
    for h in TASK_STEPS:
        vals = [d["horizons"][str(h)] for d in details if str(h) in d["horizons"]]
        metric = {"n":len(vals),"brier":np.mean([v["brier"] for v in vals],axis=(0,2)).tolist()}
        if h!=1:
            metric["rmse"]=np.sqrt(np.mean([v["mse"] for v in vals],axis=0)).tolist()
        metrics[str(h)] = metric
    briers = [v["brier"] for d in details for v in d["horizons"].values()]
    scores = dict(arms=["current whole-state model","plus observed innovation"],by_horizon=metrics,
                  occupancy_brier=np.mean(briers,axis=(0,2)).tolist(),ade_m=np.mean([d["ade"] for d in details],axis=0).tolist(),
                  new_decodes=sum(not e["reused"] for e in new_plans.values()), per_window=details,
                  plans_sha256=digest(DEST/"plans.json"),real_initial_tv=None,real_joint_step_tv=None)
    record(DEST/"reality.json",scores)
    print(json.dumps(metrics),scores["ade_m"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("issue","reality"))
    {"issue":fit_and_issue,"reality":reality}[parser.parse_args().phase]()
