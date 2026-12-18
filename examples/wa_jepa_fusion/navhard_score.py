"""Run the official v2.2 two-stage evaluator locally on sealed QinMeng trajectories."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import fields
import hashlib
import json
import lzma
import math
import os
from pathlib import Path, PurePosixPath
import pickle
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/wa-jepa-official"
DEFAULT_RUN = ROOT / "outputs/wa-jepa-fusion/navhard-local-v1"
DEVKIT = BASE / "navsim-v2.2"
CFG = DEVKIT / "navsim/planning/script/config"
SPLITS = CFG / "common/train_test_split"
sys.path.insert(0, str(BASE / "runtime"))
import yaml


def split():
    filt = yaml.safe_load((SPLITS / "scene_filter/navhard_two_stage.yaml").read_text())
    raw = yaml.safe_load((SPLITS / "navhard_two_stage.yaml").read_text())["reactive_all_mapping"]
    stages = set(filt["tokens"]), set(filt["reactive_synthetic_initial_tokens"])
    groups = {(a, b): [tuple(p) for p in pairs] for a, b, pairs in raw}
    first = [t for pair in groups for t in pair]
    second = [t for pairs in groups.values() for pair in pairs for t in pair]
    if (len(groups), len(first), len(second)) != (225, 450, 5462) or (set(first), set(second)) != stages:
        raise ValueError("Official NAVHARD filter and group mapping disagree")
    if len(stages[0] | stages[1]) != 5912:
        raise ValueError("Duplicate or overlapping evaluation tokens")
    return stages, groups


def native():
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, str(BASE))
    import score_native as nav

    nav.torch.set_num_threads(1)
    return nav


def read_predictions(run, stages):
    data = {}
    contract = run / "inference_contract.json"
    identity = hashlib.sha256(json.dumps(json.loads(contract.read_text()), sort_keys=True).encode()).hexdigest() if contract.exists() else None
    for stage, name in enumerate(("stage_one.jsonl", "stage_two.jsonl")):
        path = run / name
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # The inference process may still be appending this record.
                row = json.loads(line)
                token, poses = row["token"], row["poses"]
                if row.get("identity") != identity or identity is None or row["stage"] != ("one","two")[stage]:
                    raise ValueError(f"Prediction provenance or declared stage mismatch for {token}")
                if token not in stages[stage] or token in data:
                    raise ValueError(f"Unexpected or repeated stage {stage+1} prediction: {token}")
                if len(poses) != 8 or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in poses):
                    raise ValueError(f"Invalid 8x3 trajectory for {token}")
                if row["interval_length"] != 0.5:
                    raise ValueError(f"Invalid trajectory sampling for {token}")
                data[token] = stage, poses, hashlib.sha256(line).hexdigest()
    return data


def caches(run):
    paths = {}
    for path in (run / "metric-cache").glob("*/*/*/metric_cache.pkl"):
        token = path.parent.name
        if token in paths:
            raise ValueError(f"Duplicate metric cache for {token}")
        paths[token] = path
    return paths


def init_cache():
    global nav, processor
    nav = native()
    processor = None


class PortableSceneUnpickler(pickle.Unpickler):
    """NAVSIM's Linux release stores relative sensor paths as concrete PosixPath objects."""

    def find_class(self, module, name):
        if module == "pathlib" and name == "PosixPath":
            return PurePosixPath
        return super().find_class(module, name)


def load_synthetic(path):
    if os.name == "nt":
        from navsim.common import dataclasses
        reader = SimpleNamespace(load=lambda stream: PortableSceneUnpickler(stream).load())
        with patch.object(dataclasses, "pickle", reader):
            return nav.Scene.load_from_disk(path, None)
    return nav.Scene.load_from_disk(path, None)


def cache_synthetic(task):
    global processor
    path, run, allowed = task
    if processor is None:
        processor = nav.MetricCacheProcessor(run / "metric-cache", False, nav.TrajectorySampling(num_poses=40, interval_length=.1))
    scene = load_synthetic(path)
    token = scene.scene_metadata.initial_token
    if token not in allowed:
        return None
    scenario = nav.NavSimScenario(scene, str(nav.MAPS), nav.MAPS.name)
    if scenario.token != token:
        raise ValueError(f"Wrong synthetic token {token} in {path.name}")
    target = processor._build_file_path(scenario)
    if not target.is_file():
        cache = processor.compute_metric_cache(scenario)
        if int(cache.scene_type) != 1 or cache.human_trajectory is not None:
            raise ValueError(f"Unexpected synthetic cache structure in {token}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        with lzma.open(temp, "wb", preset=0) as stream:
            pickle.dump(cache, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temp.replace(target)
    return token


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def cache_stage_two(run, stages, workers, limit):
    raw = run / "data/synthetic-scenes"
    files = sorted(raw.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"No synthetic scene metadata under {raw}")
    attributes = run / "data/synthetic_scenes_attributes.csv"
    if attributes.exists():
        with attributes.open(encoding="utf-8", newline="") as stream:
            order = {r["synthetic_scene_token"]:(r["map_name"], r["log_name"]) for r in csv.DictReader(stream)}
        files.sort(key=lambda p: (order.get(p.stem, ("","")), p.name))
    receipts = run / "stage2-cache-sources"
    receipts.mkdir(exist_ok=True)
    pending = [p for p in files if not (receipts / (p.stem + ".json")).is_file()]
    if limit:
        pending = pending[:limit]
    tasks = ((p, run, stages[1]) for p in pending)
    if pending:
        with ProcessPoolExecutor(workers, initializer=init_cache) as pool:
            for i, (path, token) in enumerate(zip(pending, pool.map(cache_synthetic, tasks, chunksize=1)), 1):
                write_json(receipts / (path.stem + ".json"), {"source": path.name, "token": token})
                if i == 1 or i % 25 == 0:
                    print(f"Processed {i}/{len(pending)} synthetic scene pickles", flush=True)
    paths = {t: str(p.relative_to(run)) for t, p in caches(run).items() if t in stages[1]}
    write_json(run / "stage2-cache.json", {"count":len(paths), "complete": paths.keys() == stages[1], "paths": paths})
    print(f"Available synthetic caches: {len(paths)}/5462", flush=True)


def init_scores():
    global nav, official, simulator, scorer, scoring_config, model_sampling
    nav = native()
    from navsim.planning.script import run_pdm_score_from_submission as official_module
    official = official_module
    scoring_config = nav.OmegaConf.create({"traffic_agents_policy": nav.OmegaConf.load(CFG / "common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml")})
    sampling = nav.TrajectorySampling(num_poses=40, interval_length=.1)
    simulator = nav.PDMSimulator(sampling)
    config = nav.OmegaConf.load(CFG / "pdm_scoring/scorer/pdm_scorer.yaml")
    scorer = nav.PDMScorer(sampling, nav.instantiate(config.config))
    model_sampling = nav.TrajectorySampling(num_poses=8, interval_length=.5)


def save_row(directory, token, result):
    target = directory / (token + ".pkl")
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as output:
        pickle.dump(result, output, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(target)


@contextmanager
def exact_endpoint_trim(residuals):
    from nuplan.planning.simulation.observation.idm import idm_agent
    original = idm_agent.trim_path_up_to_progress

    def trim(path, progress):
        selected = original(path, progress)
        end = path.get_end_progress()
        terminal = path.get_sampled_path()[-1]
        remaining = end - progress
        ulp = max(math.ulp(terminal.x), math.ulp(terminal.y))
        if 0 < remaining <= ulp and all(p.x == terminal.x and p.y == terminal.y for p in selected):
            residuals.append(float(remaining))
            return original(path, end)
        return selected

    with patch.object(idm_agent, "trim_path_up_to_progress", trim):
        yield


def endpoint_retry(token, stage, trajectory, metadata_root):
    """Retry an upstream degenerate flat buffer using nuPlan's own exact-endpoint branch."""
    residuals = []
    cache = official.MetricCacheLoader(metadata_root).get_from_token(token)
    traffic = nav.instantiate(scoring_config.traffic_agents_policy.reactive, simulator.proposal_sampling)
    failure = {}
    try:
        nav.pdm_score(cache, trajectory, simulator.proposal_sampling, simulator, scorer, traffic)
    except Exception as exc:
        failure = {"original_error":f"{type(exc).__name__}: {exc}"}
        if not isinstance(exc, AssertionError) or str(exc) != "Agent's baseline does not intersect the agent itself":
            return None, failure
        trace = exc.__traceback__
        while trace:
            if trace.tb_frame.f_code.co_name == "propagate_agents":
                local = trace.tb_frame.f_locals
                failure["actor"] = local["agent_token"]
                failure["iteration"] = int(local["iteration"])
                failure["remaining_path_length_m"] = float(local["agent_path"].length)
                break
            trace = trace.tb_next
        if failure.get("remaining_path_length_m") != 0.0:
            return None, failure
    else:
        return None, {"original_error":"Original native failure was not reproducible"}

    trajectories = [{}, {}]
    trajectories[stage][token] = trajectory
    with exact_endpoint_trim(residuals):
        row, = official.run_pdm_score(scoring_config, *trajectories, simulator, scorer, metadata_root)
    if not residuals or not bool(row.valid.iloc[0]):
        return None, failure
    return row, {**failure, "method":"nuplan_trim_exact_endpoint", "upstream_valid":False,
                 "affected_calls":len(residuals), "max_remaining_m":max(residuals)}


def score_batch(task):
    entries, directory = task
    by_stage = [{}, {}]
    with TemporaryDirectory(dir=directory) as tmp:
        metadata = Path(tmp) / "metadata"
        metadata.mkdir()
        cache_paths = [path.resolve().as_posix() for _, _, path in entries]
        (metadata / "paths.csv").write_text("\n".join(["file_name", *cache_paths]), encoding="utf-8")
        for token, (stage, poses, _), _ in entries:
            by_stage[stage][token] = nav.Trajectory(nav.np.asarray(poses, dtype=nav.np.float64), model_sampling)
        rows = official.run_pdm_score(scoring_config, *by_stage, simulator, scorer, Path(tmp))
        indexed = {row.token.iloc[0]: row for row in rows}
        if len(rows) != len(entries) or len(indexed) != len(entries):
            raise ValueError("Official scorer returned incomplete/duplicate rows")
        scored_count = 0
        for token, (stage, _, digest), path in entries:
            row = indexed[token]
            repair = None
            if not bool(row.valid.iloc[0]):
                row, repair = endpoint_retry(token, stage, by_stage[stage][token], Path(tmp))
                if row is None:
                    error = {"token":token, "stage":stage+1, "prediction_sha256":digest,
                             "cache_signature":signature(path), **repair}
                    write_json(directory.parent / "reactive-score-errors" / (token + ".json"), error)
                    continue
            if int(row.frame_type.iloc[0]) != stage:
                raise ValueError(f"Official scorer returned wrong stage for {token}")
            result = {"prediction_sha256": digest, "cache_signature": signature(path), "row":row,
                      "origin":"computed", "numeric_repair":repair}
            save_row(directory, token, result)
            if repair:
                write_json(directory.parent / "endpoint-repairs" / (token + ".json"), {"token":token, **repair})
            scored_count += 1
    return scored_count


def signature(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns)


def scored(run, predictions, paths):
    results = {}
    for token, (_, _, digest) in predictions.items():
        file = run / "reactive-score-rows" / (token + ".pkl")
        if file.is_file() and token in paths:
            with file.open("rb") as stream:
                value = pickle.load(stream)
            if value["prediction_sha256"] == digest and value["cache_signature"] == signature(paths[token]):
                results[token] = value["row"]
    return results


def reuse_equal_rows(reference, stages, waiting, directory):
    reference_predictions = read_predictions(reference, stages)
    changed = []
    reused = 0
    for token, prediction, cache in waiting:
        source_prediction = reference_predictions.get(token)
        if source_prediction is None:
            continue
        stage, poses, digest = prediction
        if source_prediction[:2] != (stage, poses):
            changed.append((token, prediction, cache))
            continue
        origin = reference / "reactive-score-rows" / (token + ".pkl")
        if not origin.exists():
            error_path = reference / "reactive-score-errors" / (token + ".json")
            if error_path.exists():
                error = json.loads(error_path.read_text())
                if error["prediction_sha256"] == source_prediction[2] and tuple(error["cache_signature"]) == signature(cache):
                    error.update(origin="identical_reference_trajectory", prediction_sha256=digest)
                    write_json(directory.parent / "reactive-score-errors" / (token + ".json"), error)
            continue  # The base worker will score this exact trajectory.
        with origin.open("rb") as stream:
            result = pickle.load(stream)
        if result["prediction_sha256"] != source_prediction[2] or result["cache_signature"] != signature(cache):
            continue
        result.update(origin="identical_reference_trajectory", reference_prediction_sha256=source_prediction[2],
                      prediction_sha256=digest)
        save_row(directory, token, result)
        if result.get("numeric_repair"):
            write_json(directory.parent / "endpoint-repairs" / (token + ".json"),
                       {"token":token, "origin":result["origin"], **result["numeric_repair"]})
        reused += 1
    return changed, reused


def score(run, stages, groups, workers, limit, follow, reference, retry_failed):
    native()  # Install pinned package paths before reading cached DataFrames.
    directory = run / "reactive-score-rows"
    directory.mkdir(parents=True, exist_ok=True)
    last_report = -1
    with ProcessPoolExecutor(workers, initializer=init_scores) as pool:
        while True:
            predictions, paths = read_predictions(run, stages), caches(reference or run)
            completed = scored(run, predictions, paths)
            failed = current_failures(run, predictions, paths) - completed.keys()
            if retry_failed:
                failed = set()
                retry_failed = False
            waiting = [(t, row, paths[t]) for t, row in predictions.items() if t in paths and t not in completed and t not in failed]
            reused = 0
            if reference:
                waiting, reused = reuse_equal_rows(reference, stages, waiting, directory)
            if limit:
                waiting = waiting[:limit]
            if waiting or not follow:
                print(f"{len(completed)} sealed scores, {len(waiting)} ready, {len(predictions.keys()-paths.keys())} awaiting cache", flush=True)
            size = 4
            tasks = [(waiting[i:i+size], directory) for i in range(0,len(waiting),size)]
            done = len(completed) + reused
            for count in pool.map(score_batch, tasks):
                done += count
                print(f"Scored {done}/5912", flush=True)
            if not follow or last_report < 0 or done - last_report >= 50 or done + len(failed) == 5912:
                summarize(run, stages, groups, predictions, paths)
                last_report = done
            if not follow or done + len(failed) == 5912:
                return
            if not waiting:
                time.sleep(20)


def current_failures(run, predictions, paths):
    failed = set()
    for path in (run / "reactive-score-errors").glob("*.json"):
        error = json.loads(path.read_text())
        token = error["token"]
        if token in predictions and token in paths and error["prediction_sha256"] == predictions[token][2] and tuple(error["cache_signature"]) == signature(paths[token]):
            failed.add(token)
    return failed


def summarize(run, stages, groups, predictions, paths):
    nav = native()
    from navsim.common.dataclasses import PDMResults
    from navsim.planning.script import run_pdm_score_from_submission as official
    rows = scored(run, predictions, paths)
    ready_groups = {ab: pairs for ab, pairs in groups.items() if all(
        t in rows for t in (*ab, *(t for p in pairs for t in p)))}
    report = {"split":"navhard_two_stage", "devkit":"NAVSIM v2.2", "traffic_agents_policy":"NavsimIDMTrafficAgents",
              "total_windows":5912, "expected_per_stage":[450,5462],
              "predictions":[len(s & predictions.keys()) for s in stages],
              "metric_caches":[len(s & paths.keys()) for s in stages],
              "reactive_scores":[len(s & rows.keys()) for s in stages],
              "complete_groups":len(ready_groups), "total_groups":225, "complete": len(ready_groups) == 225}
    sources = [SPLITS / "navhard_two_stage.yaml", CFG / "pdm_scoring/scorer/pdm_scorer.yaml",
               CFG / "common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml",
               DEVKIT / "navsim/planning/script/run_pdm_score_from_submission.py"]
    if (run / "inference_contract.json").is_file():
        sources.append(run / "inference_contract.json")
    report["source_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    reused = [0, 0]
    repaired = {}
    for token in rows:
        with (run / "reactive-score-rows" / (token + ".pkl")).open("rb") as stream:
            result = pickle.load(stream)
            if result.get("origin") == "identical_reference_trajectory":
                reused[predictions[token][0]] += 1
            if result.get("numeric_repair"):
                repaired[token] = result["numeric_repair"]
    report["upstream_invalid_recovered_at_exact_endpoint"] = repaired
    report["unresolved_tokens"] = sorted(current_failures(run, predictions, paths) - rows.keys())
    affected_pairs = []
    affected_groups = []
    for ab, branches in groups.items():
        touched = [pair for pair in [ab, *branches] if any(t in repaired for t in pair)]
        affected_pairs.extend(touched)
        if touched:
            affected_groups.append(ab)
    report["endpoint_repair_counts"] = {"windows_per_stage":[len(s & repaired.keys()) for s in stages],
                                        "adjacent_pairs":len(affected_pairs), "groups":len(affected_groups)}
    report["groups_with_endpoint_repair"] = affected_groups
    report["raw_score_reused_per_stage"] = reused
    report["raw_score_computed_per_stage"] = [count - shared for count, shared in zip(report["reactive_scores"], reused)]
    sampling = nav.TrajectorySampling(num_poses=40, interval_length=.1)
    if rows:
        df = nav.pd.concat(rows.values(), ignore_index=True).set_index("token")
        comforts = {}
        for a, b in groups:
            if a in rows and b in rows:
                aggregator = official.SceneAggregator(a, b, df, sampling)
                comfort = aggregator.aggregate_scores(one_stage_only=True)["two_frame_extended_comfort"].iloc[0]
                comforts[a] = comforts[b] = float(comfort)
        if comforts:
            stage_one = df.loc[list(comforts)].copy()
            stage_one["two_frame_extended_comfort"] = stage_one.index.map(comforts)
            stage_one = official.compute_final_scores(stage_one)
            if not nav.np.isfinite(stage_one["score"]).all():
                raise ValueError("Nonfinite stage-one PDM results")
            report["paired_original_windows"] = len(stage_one)
            report["paired_stage_one_epdms"] = float(stage_one["score"].mean())
            stage_one[["token","score"]].to_csv(run / "stage_one_paired_epdms.csv", index=False)
    if ready_groups:
        tokens = [t for ab, pairs in ready_groups.items() for t in (*ab, *(x for pair in pairs for x in pair))]
        df = official.compute_final_scores(official.create_scene_aggregators(ready_groups, df.loc[tokens].reset_index(), sampling))
        metrics = [f.name for f in fields(PDMResults) if f.name in df and f.name != "pdm_score"]
        metrics += ["two_frame_extended_comfort","score"]
        compact = df[["token","frame_type","weight",*metrics]]
        if not nav.np.isfinite(compact[["weight", *metrics]].to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite scores or weights after official two-frame aggregation")
        combined, first, second = official.calculate_individual_mapping_scores(compact.drop(columns="frame_type"), ready_groups)
        key = "epdms" if report["complete"] else "complete_groups_only_epdms"
        report[key] = {stage: series.astype(float).to_dict() for stage, series in [
            ("combined",combined), ("stage_one",first), ("stage_two",second)]}
        compact.to_csv(run / "paired_reactive_epdms.csv", index=False)
    write_json(run / "reactive_epdms.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["cache-stage-two","score","summary"])
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--workers", type=int, choices=range(1,17), default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--follow", action="store_true", help="Continue scoring as local predictions and caches arrive.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously unresolved predictions once.")
    parser.add_argument("--reference-run", type=Path, help="Use this run's metric caches and reuse exactly identical per-token rollouts.")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    reference = args.reference_run.resolve() if args.reference_run else None
    if reference == run:
        raise ValueError("Reference scores must come from a separate run")
    stages, groups = split()
    if args.action == "cache-stage-two":
        cache_stage_two(run, stages, args.workers, args.limit)
    elif args.action == "score":
        score(run, stages, groups, args.workers, args.limit, args.follow, reference, args.retry_failed)
    else:
        predictions, paths = read_predictions(run, stages), caches(reference or run)
        summarize(run, stages, groups, predictions, paths)


if __name__ == "__main__":
    main()
