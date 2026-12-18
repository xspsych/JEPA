"""Score previously issued complete scene laws on disjoint future four-camera clips."""
import argparse
import json
from pathlib import PurePosixPath
import shutil
import tarfile

import numpy as np

from scene_checks import model_from_issue
from scene_io import OUT, ROOT, digest, encode_context, log_frames, native, picture, rows, setup, torch
from scene_replay import TASK_STEPS, load, open_state, record
from scene_state import camera_basis, vehicle_events

STEPS = (4, 8)
RECEIPTS = ROOT/"camera-receipts"


def target_hist(row, step):
    end = row["index"] + step
    return log_frames(row["log"])[end-3:end+1]


def issued_rows():
    issued = json.loads((ROOT/"publications.json").read_text())["entries"]
    test = [r for r in rows() if r["role"]=="final"]
    if [e["token"] for e in issued] != [r["token"] for r in test]:
        raise ValueError("Camera receipts do not match the issued origins")
    return list(zip(issued, test))


def prepare():
    wanted = {}
    for _,row in issued_rows():
        group = wanted.setdefault(row["shard"], set())
        for step in STEPS:
            for frame in target_hist(row, step):
                if frame["timestamp"] <= row["timestamp"]:
                    raise ValueError("Target camera clip overlaps issuance imagery")
                group.update(frame["cams"][cam]["data_path"] for cam in native.CAMS)
    for shard, paths in wanted.items():
        needed = {p for p in paths if not (RECEIPTS/p).is_file()}
        if not needed:
            continue
        archive = OUT/"archives"/f"openscene_sensor_test_camera_{shard}.tgz"
        with tarfile.open(archive, "r|gz") as tar:
            for entry in tar:
                parts = PurePosixPath(entry.name).parts
                rel = "/".join(parts[3:])
                if parts[:3] != ("openscene-v1.1","sensor_blobs","test") or rel not in needed or not entry.isfile():
                    continue
                dest = RECEIPTS/rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix(".partial")
                with temp.open("wb") as stream:
                    shutil.copyfileobj(tar.extractfile(entry),stream)
                temp.replace(dest)
                needed.remove(rel)
                if not needed:
                    break
        if needed:
            raise ValueError(f"Missing {len(needed)} target camera frames in shard {shard}")
    print("Disjoint future camera clips ready", flush=True)


@torch.inference_mode()
def score():
    pairs = issued_rows()
    model = model_from_issue()
    net, _ = setup()
    native.picture = lambda rel: picture(RECEIPTS/rel)
    squared = {str(h):[] for h in STEPS}
    skipped = {str(h):0 for h in STEPS}
    arms = ("occupancy", "raw_occupancy", "prior_occupancy", "train_prevalence")
    brier = {arm: [] for arm in arms}
    matched = {str(h):0 for h in TASK_STEPS}
    with np.load(ROOT/"parameters.npz") as parameters:
        prevalence = parameters["prevalence"]
    details = []
    for entry, row in pairs:
        state, _ = open_state(entry)
        raw = load(row)
        for step in TASK_STEPS:
            frames = log_frames(row["log"])[row["index"]+1:row["index"]+step+1]
            if any(np.argmax(f["driving_command"]) != entry["cmd"] for f in frames):
                if step in STEPS:
                    skipped[str(step)] += 1
                continue
            matched[str(step)] += 1
            truth = vehicle_events(frames[-1])
            for arm in arms:
                forecast = prevalence if arm=="train_prevalence" else np.asarray(entry[arm][str(step)])
                brier[arm].append((forecast-truth)**2)
            if step not in STEPS:
                continue
            hist = target_hist(row, step)
            scene = camera_basis(encode_context(net, native.features(hist)).astype(float))
            prediction = model.center.affine(state,model.decay**step)
            fresh = model.center.affine(raw,model.decay**step)
            errors = [float(np.mean((x-scene)**2)) for x in (raw.scene,prediction.scene,model.center.scene,fresh.scene)]
            squared[str(step)].append(errors)
            details.append(dict(token=row["token"],step=step,target=hist[-1]["token"],squared_errors=errors))
    order = ("persistence","closed_posterior","training_mean","fresh_observation_same_dynamics")
    metrics = {h:dict(windows=len(scores),command_changed=skipped[h],
                        rmse=dict(zip(order,np.sqrt(np.mean(scores,axis=0)).tolist())) if scores else None)
               for h,scores in squared.items()}
    record(ROOT/"camera_scores.json", dict(publications_sha256=digest(ROOT/"publications.json"),
           clips_share_no_input_frames=True,metrics=metrics,per_target=details,squared_error_order=order,
           same_command_occupancy={"matched":matched,"brier":{k:float(np.mean(v)) for k,v in brier.items()}}))
    print(json.dumps(metrics,indent=1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","score","both"))
    phase = parser.parse_args().phase
    if phase in ("prepare","both"):
        prepare()
    if phase in ("score","both"):
        score()
