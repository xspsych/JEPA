"""Pair frozen seed-1 predictions under NAVSIM v2.2 one-stage LogReplay scoring."""
import argparse
import hashlib
import json
import lzma
import pickle
from dataclasses import fields

from navhard_score import BASE, CFG, DEFAULT_RUN, SPLITS, native, write_json, yaml


OUT = DEFAULT_RUN.parent
ADAPTED = OUT / "navhard-qinmeng-adapt-v1/innovation_only"
RUN = OUT / "navtest-qinmeng-v1"
SPLIT = SPLITS / "scene_filter/navtest.yaml"


def read_stage(folder):
    contract = json.loads((folder / "inference_contract.json").read_bytes())
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    result = {}
    for line in (folder / "stage_one.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        token = row["token"]
        if row["identity"] != identity or row["stage"] != "one" or row["interval_length"] != .5 or token in result:
            raise ValueError(f"Invalid prediction provenance: {token}")
        result[token] = row["poses"]
    return result


def score_row(nav, cache, poses, token, sampler, simulator, scorer, traffic):
    arr = nav.np.asarray(poses, dtype=nav.np.float32)
    if arr.shape != (8, 3) or not nav.np.isfinite(arr).all():
        raise ValueError(f"Invalid trajectory: {token}")
    trajectory = nav.Trajectory(arr, nav.TrajectorySampling(time_horizon=4, interval_length=.5))
    row, states = nav.pdm_score(cache, trajectory, sampler, simulator, scorer, traffic)
    start = cache.ego_state.rear_axle
    end = nav.relative_to_absolute_poses(start, [nav.StateSE2(*arr[-1])])[0]
    return row.assign(token=token, valid=True, log_name=cache.log_name, frame_type=cache.scene_type,
                      start_time=cache.timepoint.time_s, start_point_x=start.x, start_point_y=start.y,
                      endpoint_x=end.x, endpoint_y=end.y, ego_simulated_states=[states])


def main(panel):
    nav = native()
    from navsim.common.dataclasses import PDMResults
    from navsim.common.enums import SceneFrameType
    split = yaml.safe_load(SPLIT.read_bytes())
    allowed = set(split["tokens"])
    original, adapted = map(read_stage, (DEFAULT_RUN, ADAPTED))
    if set(original) != set(adapted):
        raise ValueError("Incomplete paired stage-one archives")
    rows = {t: (original[t], adapted[t]) for t in allowed & original.keys()}
    source = {t: "archived_original" for t in rows}
    fallback = {}
    if panel != "archived":
        if panel != "pooled":
            rows.clear()
            source.clear()
        extra_file = RUN / ("shard30" if panel == "pooled" else panel) / "predictions.json"
        for r in json.loads(extra_file.read_bytes()):
            t = r["token"]
            if panel == "pooled" and t in rows and rows[t] == (r["wa_jepa"], r["qinmeng"]):
                continue
            if t not in allowed or t in rows:
                raise ValueError(f"Duplicate or ineligible extra prediction: {t}")
            rows[t] = (r["wa_jepa"], r["qinmeng"])
            source[t], fallback[t] = r["source"], r

    paths = {p.parent.name: p for p in (DEFAULT_RUN / "metric-cache").glob("*/*/*/metric_cache.pkl")
             if p.parent.name in rows}
    sampler = nav.TrajectorySampling(num_poses=40, interval_length=.1)
    sim, traffic = nav.PDMSimulator(sampler), nav.LogReplayTrafficAgents(sampler)
    scorer = nav.PDMScorer(sampler, nav.instantiate(nav.OmegaConf.load(CFG / "pdm_scoring/scorer/pdm_scorer.yaml").config))
    processor = nav.MetricCacheProcessor(None, False, sampler)
    previous_log = frames = None
    parts = {"wa_jepa": [], "qinmeng": []}
    for i, token in enumerate(sorted(rows, key=lambda t: (fallback.get(t, {}).get("log", ""), t)), 1):
        if token in paths:
            with lzma.open(paths[token], "rb") as f:
                cache = pickle.load(f)
        else:
            r = fallback[token]
            if r["log"] != previous_log:
                previous_log = r["log"]
                file = next(root / (previous_log + ".pkl") for root in (BASE / "data/logs", OUT / "data/logs",
                            DEFAULT_RUN / "data/logs", RUN / "sparse/logs") if (root / (previous_log + ".pkl")).is_file())
                with file.open("rb") as f:
                    frames = pickle.load(f)
            j = r["index"]
            if frames[j]["token"] != token or j < 3 or j + 10 >= len(frames):
                raise ValueError(f"Invalid cache source: {token}")
            scene = nav.Scene.from_scene_dict_list(frames[j-3:j+11], None, 4, 10, nav.SensorConfig.build_no_sensors())
            cache = processor.compute_metric_cache(nav.NavSimScenario(scene, str(nav.MAPS), nav.MAPS.name))
        if cache.scene_type != SceneFrameType.ORIGINAL or cache.log_name not in split["log_names"]:
            raise ValueError(f"Invalid official scene: {token}")
        baseline, candidate = rows[token]
        args = (token, sampler, sim, scorer, traffic)
        row = score_row(nav, cache, baseline, *args)
        parts["wa_jepa"].append(row)
        parts["qinmeng"].append(row if baseline == candidate else score_row(nav, cache, candidate, *args))
        if i % 50 == 0 or i == len(rows):
            print(f"Scored {i}/{len(rows)}", flush=True)

    reports, tables = {}, []
    metrics = [f.name for f in fields(PDMResults) if f.name != "pdm_score"]
    metrics = [k for k in metrics if k in parts["wa_jepa"][0] and k not in
               ("weighted_metrics", "weighted_metrics_array", "multiplicative_metrics_prod")]
    metrics += ["two_frame_extended_comfort", "score"]
    for arm, records in parts.items():
        raw = nav.pd.concat(records, ignore_index=True)
        pairs = nav.infer_start_adjacent_mapping(raw)
        df = nav.compute_final_scores(nav.create_scene_aggregators(pairs, raw, sampler)).set_index("token").sort_index()
        if set(df.index) != set(rows) or not df.valid.all() or not df.score.between(0, 1).all():
            raise ValueError("Incomplete official scores")
        reports[arm] = {k: float(df[k].mean()) * 100 for k in metrics}
        tables.append(df[["log_name", *metrics]] if arm == "wa_jepa" else df[metrics])
    paired = tables[0].join(tables[1], lsuffix="_wa_jepa", rsuffix="_qinmeng")
    paired["source"] = nav.pd.Series(source)
    paired["path_changed"] = [rows[t][0] != rows[t][1] for t in paired.index]
    delta = paired["delta_points"] = 100 * (paired.score_qinmeng - paired.score_wa_jepa)
    folder = RUN / panel
    folder.mkdir(parents=True, exist_ok=True)
    paired.to_csv(folder / "paired.csv")
    report = dict(protocol="NAVSIM v2.2 navtest one-stage non-reactive, log replay, HPF", seed=1,
                  official_tokens=len(allowed), evaluated=len(paired), logs=paired.log_name.nunique(),
                  adjacent_pairs=len(pairs), path_changed=int(paired.path_changed.sum()),
                  better=int((delta > 1e-8).sum()), worse=int((delta < -1e-8).sum()),
                  source_counts=paired.source.value_counts().to_dict(), scores=reports,
                  mean_delta_points=float(delta.mean()),
                  changed_rows=paired.loc[paired.path_changed | (delta.abs() > 1e-8),
                                          ["path_changed", "delta_points"]].to_dict("index"),
                  split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest())
    if panel == "sparse":
        manifest = json.loads((RUN / panel / "manifest.json").read_bytes())
        census = json.loads((RUN / "full_gate_census.json").read_bytes())
        affected, active = set(manifest["affected"]), set(census["active_tokens"])
        if (set(paired.index) != set(manifest["windows"]) or len(allowed) != manifest["denominator"]
                or set(paired[paired.path_changed].index) - active
                or {t:p for t,p in pairs.items() if t in affected} != manifest["adjacent"]
                or delta.loc[~delta.index.isin(affected)].abs().max() > 1e-10):
            raise ValueError("Sparse support does not reproduce full-split adjacency or unchanged trajectories")
        report["full_split_delta_points"] = float(delta.loc[sorted(affected)].sum() / len(allowed))
        report["full_split_unaffected"] = len(allowed - affected)
        full_deltas = {}
        for k in metrics:
            differences = (paired[k + "_qinmeng"] - paired[k + "_wa_jepa"]).loc[sorted(affected)]
            denominator = census["total_official_pairs"] if k == "two_frame_extended_comfort" else len(allowed)
            full_deltas[k] = float(100 * differences.sum() / denominator)
        report["full_split_metric_delta_points"] = full_deltas
        report["interpretation"] = "Arm means describe support only. Full-split delta uses every official navtest window."
    write_json(folder / "result.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["archived", "shard30", "pooled", "sparse"], default="archived")
    main(parser.parse_args().panel)
