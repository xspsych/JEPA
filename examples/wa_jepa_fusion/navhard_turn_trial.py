"""Calibrate on local navtrain logs and issue a frozen, AgentInput-only NAVHARD trial."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sys

from panel import BASE, OUT, parent_id, yaml
from navhard_score import DEFAULT_RUN, SPLITS, read_predictions, split
sys.path.insert(0, str(BASE))
import score_native as nav
from run_navtest import poses, relative
from navhard_turn_agent import QinMengTurnAgent, TURN_RAD, retime, turn_demand
import numpy as np


RUN = OUT / "navhard-turn-v1"
CAL = RUN / "calibration.json"
BASE_HASHES = ["6a25a260456e91d3552d30b0f525cd3451ade62d0eacc5d34c0c0ebae5532726",
               "f55db7990e9c3a5d5e79449d7461b63469eb64fc3ed0aa1f316b9f160d98af55"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(path)


def record(path, obj):
    freeze(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode())


def fit():
    folder = SPLITS / "scene_filter"
    train_file = folder / "navtrain.yaml"
    def load(path):
        return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    train = load(train_file)
    allowed, names = set(train["tokens"]), set(train["log_names"])
    reserved, test_drives = set(), set()
    for name in ("navtest", "navhard_two_stage"):
        test = load(folder / (name + ".yaml"))
        reserved.update(test["tokens"])
        reserved.update(test.get("reactive_synthetic_initial_tokens", []))
        test_drives.update(map(parent_id, test["log_names"]))
    if allowed & reserved:
        raise ValueError("Official train/test token overlap")
    sources, used, peaks = {}, set(), []
    counts = Counter()
    for path in sorted((OUT / "data/logs").glob("*.pkl")):
        if path.stem not in names or parent_id(path.stem) in test_drives:
            continue
        with path.open("rb") as stream:
            frames = pickle.load(stream)
        xyz = poses(frames)
        turns = 0
        n = 0
        for i, row in enumerate(frames):
            token = row["token"]
            if token not in allowed:
                continue
            counts["official_tokens_in_logs"] += 1
            if i + 8 >= len(frames) or not all(400000 < frames[j+1]["timestamp"] - frames[j]["timestamp"] < 550000
                                               for j in range(i, i + 8)):
                counts["skipped_clock_or_horizon"] += 1
                continue
            if token in used:
                raise ValueError(f"Duplicate training token {token}")
            used.add(token)
            angle, peak = turn_demand(relative(xyz[i+1:i+9], xyz[i]))
            if angle >= TURN_RAD:
                peaks.append(peak)
                turns += 1
            n += 1
        sources[path.stem] = dict(sha256=digest(path), windows=n, turns=turns)
    if not peaks or not set(used).isdisjoint(reserved):
        raise ValueError("No valid independent turn calibration")
    limit = float(np.quantile(peaks, .90))
    result = dict(schema="navtrain-turn-demand-v1", quantile=.90, limit_m_s2=limit, net_turn_degrees=15,
                  navtrain_filter_sha256=digest(train_file), log_sources=sources, counts=dict(counts),
                  windows=len(used), turns=len(peaks), physical_drives=len({parent_id(k) for k in sources}),
                  test_token_overlap=0, test_physical_drive_overlap=0,
                  token_set_sha256=hashlib.sha256("\n".join(sorted(used)).encode()).hexdigest())
    record(CAL, result)
    print({k:v for k,v in result.items() if k != "log_sources"}, flush=True)


def issue():
    stages, _ = split()
    baseline = read_predictions(DEFAULT_RUN, stages)
    if set(baseline) != stages[0] | stages[1]:
        raise ValueError("Incomplete seed-1 predictions")
    paths = [DEFAULT_RUN / f"stage_{stage}.jsonl" for stage in ("one", "two")]
    if list(map(digest, paths)) != BASE_HASHES:
        raise ValueError("Baseline trajectory digest mismatch")
    contract = dict(policy="WA-JEPA seed 1 with train-calibrated turn retiming", base_contract=json.loads(
                    (DEFAULT_RUN / "inference_contract.json").read_bytes()), source_sha256=BASE_HASHES,
                    calibration_sha256=digest(CAL), agent_sha256=digest(Path(__file__).with_name("navhard_turn_agent.py")),
                    planner_input="NAVSIM AgentInput: cam_l0,cam_f0,cam_r0,cam_b0 and local ego history/command",
                    output="8 local [x_m,y_m,yaw_rad] poses, dt=0.5s", requires_scene=False)
    record(RUN / "inference_contract.json", contract)
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    limit = json.loads(CAL.read_bytes())["limit_m_s2"]
    for index, stage in enumerate(("one", "two")):
        lines, changed = [], 0
        for token in sorted(stages[index]):
            path = np.asarray(baseline[token][1], dtype=np.float32)
            new = retime(path, limit)
            modified = not np.array_equal(new, path)
            changed += modified
            row = dict(token=token, stage=stage, interval_length=.5, identity=identity, retimed=modified,
                       poses=new.tolist())
            lines.append(json.dumps(row, separators=(",", ":"), allow_nan=False))
        freeze(RUN / f"stage_{stage}.jsonl", ("\n".join(lines)+"\n").encode())
        print(f"Stage {stage}: {changed}/{len(lines)} trajectories retimed", flush=True)
    if read_predictions(RUN, stages).keys() != baseline.keys():
        raise ValueError("Frozen candidate coverage mismatch")


def verify(run=RUN, agent=None):
    from navhard_infer import AgentInput, SceneReader, load_original, synthetic_input
    nav.torch.set_num_threads(4)
    nav.torch.backends.cuda.matmul.allow_tf32 = True
    nav.torch.backends.cudnn.allow_tf32 = True
    if agent is None:
        agent = QinMengTurnAgent(calibration_path=CAL, config_path=str(BASE / "upstream/configs/wa_jepa_navsim_epdms.yaml"),
                             checkpoint_path=str(BASE / "model_state_dict.pt"),
                             config_overrides=["model.vjepa2_ckpt=null", "model.require_pretrained=false"],
                             trajectory_sampling=nav.TrajectorySampling(time_horizon=4, interval_length=.5))
    if agent.requires_scene:
        raise ValueError("Official inference accepts AgentInput only")
    agent.initialize()
    sensors = agent.get_sensor_config()
    originals = json.loads((DEFAULT_RUN / "original-image-manifest.json").read_bytes())
    roots = [DEFAULT_RUN / "data/original-sensors", OUT / "data/images", BASE / "data/images"]
    logs = [DEFAULT_RUN / "data/logs", OUT / "data/logs", BASE / "data/logs"]
    chosen = []
    for stage in ("one", "two"):
        rows = sorted((json.loads(line) for line in (run / f"stage_{stage}.jsonl").read_bytes().splitlines()),
                      key=lambda r:r["token"])
        for modified in (True, False):
            selected = next((r for r in rows if r.get("retimed", r.get("action")!="base")==modified),None)
            if selected:
                chosen.append(selected)
    synthetic = {r["token"] for r in chosen if r["stage"] == "two"}
    files = {}
    for receipt in (DEFAULT_RUN / "stage2-cache-sources").glob("*.json"):
        meta = json.loads(receipt.read_bytes())
        if meta["token"] in synthetic:
            files[meta["token"]] = DEFAULT_RUN / "data/synthetic-scenes" / meta["source"]
        if files.keys() == synthetic:
            break
    replay = []
    with nav.torch.inference_mode():
        for row in [*chosen, chosen[0]]:
            token = row["token"]
            if token in originals:
                info = originals[token]
                log = next(p / (info["log"] + ".pkl") for p in logs if (p / (info["log"] + ".pkl")).is_file())
                frames = load_original(log)
                end = next(i for i, frame in enumerate(frames) if frame["token"] == token)
                root = next(p for p in roots if all((p / f).is_file() for f in info["images"]))
                packet = AgentInput.from_scene_dict_list(frames[end-3:end+1], root, 4, sensors)
            else:
                with files[token].open("rb") as stream:
                    raw = SceneReader(stream).load()
                packet = synthetic_input(raw["scene_metadata"], raw["frames"][:4],
                                         DEFAULT_RUN / "data/synthetic-sensors", sensors)
            actual = agent.compute_trajectory(packet)
            expected = np.asarray(row["poses"], dtype=np.float32)
            delta = float(np.max(np.abs(actual.poses - expected)))
            if actual.trajectory_sampling.interval_length != .5 or actual.poses.shape != (8, 3) or not np.isfinite(delta) or delta > 1e-5:
                raise ValueError(f"Direct planner disagrees with sealed output for {token}: {delta}")
            action = {"retimed":row["retimed"]} if "retimed" in row else {"action":row["action"]}
            replay.append(dict(token=token, stage=row["stage"], max_abs=delta, **action))
    result = dict(requires_scene=agent.requires_scene, gpu=nav.torch.cuda.get_device_name(), replay=replay,
                  selection="First token in sorted order for each (stage,retimed); repeat first after other windows.")
    record(run / "gpu-entry-check.json", result)
    print(json.dumps(result))


def compare(run=RUN):
    from navhard_compare import summarize_arm
    stages, groups = split()
    base, _, left, _, fixed_old = summarize_arm(DEFAULT_RUN, stages, groups)
    new, _, right, _, fixed_new = summarize_arm(run, stages, groups)
    gain = {k: new[k]-base[k] for k in base}
    differences, unaffected = [], []
    for group, pairs in groups.items():
        diff = 100 * (right[group][2] - left[group][2])
        differences.append(diff)
        if (set(group) | {t for p in pairs for t in p}).isdisjoint(fixed_new | fixed_old):
            unaffected.append(diff)
    metric_reports = [json.loads((p / "reactive_epdms.json").read_bytes()) for p in (DEFAULT_RUN, run)]
    a, b = [r["epdms"]["combined"] for r in metric_reports]
    result = dict(baseline=base, candidate=new, delta_points=gain, groups=len(groups),
                  improved=sum(d>1e-9 for d in differences), worsened=sum(d< -1e-9 for d in differences),
                  tied=sum(abs(d)<=1e-9 for d in differences), endpoint_repairs=[len(fixed_old),len(fixed_new)],
                  without_endpoint_repair=dict(groups=len(unaffected), delta_points=float(np.mean(unaffected))),
                  metric_delta_points={k:100*(b[k]-a[k]) for k in a},
                  computed=metric_reports[1]["raw_score_computed_per_stage"],
                  reused=metric_reports[1]["raw_score_reused_per_stage"])
    record(run / "paired-comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "issue", "verify", "compare"])
    args = parser.parse_args()
    {"fit":fit, "issue":issue, "verify":verify, "compare":compare}[args.action]()
