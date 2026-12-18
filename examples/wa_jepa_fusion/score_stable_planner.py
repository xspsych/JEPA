"""Settle three archived OpenScene plans on the same final NAVSIM one-stage panel."""
import argparse
import hashlib
import json
import pickle
import sys

from panel import OUT, BASE

sys.path.insert(0, str(BASE))
import score_native as nav
import numpy as np
import pandas as pd


DEST = OUT / "stable-planner-score-v1"
METRICS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "time_to_collision_within_bound", "ego_progress",
           "lane_keeping", "history_comfort", "two_frame_extended_comfort"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Replay:
    def __init__(self, data_root=OUT/"data"):
        self.data_root = data_root
        self.sampling = nav.TrajectorySampling(num_poses=40, interval_length=.1)
        self.path_sampling = nav.TrajectorySampling(time_horizon=4, interval_length=.5)
        cfg = nav.OmegaConf.load(BASE/"navsim-v2.2/navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml")
        self.scorer = nav.PDMScorer(self.sampling, nav.instantiate(cfg.config))
        self.sim = nav.PDMSimulator(self.sampling)
        self.traffic = nav.LogReplayTrafficAgents(self.sampling)
        self.processor = nav.MetricCacheProcessor(None, False, self.sampling)
        self.active_log = None

    def score_origin(self, log, drive, index, token, timestamp, paths):
        if self.active_log != log:
            with (self.data_root/"logs"/(log+".pkl")).open("rb") as stream:
                self.frames = pickle.load(stream)
            self.active_log = log
        if int(self.frames[index]["timestamp"]) != timestamp:
            raise ValueError("Signed cutoff differs from OpenScene")
        scene = nav.Scene.from_scene_dict_list(self.frames[index-3:index+11], self.data_root/"images", 4, 10,
                                               nav.SensorConfig.build_no_sensors())
        scenario = nav.NavSimScenario(scene, str(nav.MAPS), nav.MAPS.name)
        if scenario.token != token:
            raise ValueError("Mismatched OpenScene token")
        cache = self.processor.compute_metric_cache(scenario)
        gt = scene.get_future_trajectory(8).poses
        results = {}
        for arm, trajectory in paths.items():
            path = np.asarray(trajectory, dtype=np.float64)
            if path.shape != (8, 3) or not np.isfinite(path).all():
                raise ValueError("Invalid signed trajectory")
            metrics, states = nav.pdm_score(cache, nav.Trajectory(path, self.path_sampling), self.sampling,
                                            self.sim, self.scorer, self.traffic)
            dist = np.linalg.norm(path[:, :2] - gt[:, :2], axis=1)
            metrics = metrics.assign(token=token, log_name=log, drive=drive, start_time=timestamp/1e6,
                                     frame_type=cache.scene_type, ade_m=float(dist.mean()), fde_m=float(dist[-1]))
            metrics["ego_simulated_states"] = [states]
            results[arm] = metrics
        return results

    def aggregate(self, rows, expected_pairs=None):
        table = pd.concat(rows, ignore_index=True)
        pairs = nav.infer_start_adjacent_mapping(table)
        if expected_pairs is not None and pairs != expected_pairs:
            raise ValueError("Native adjacent pairs do not match the signed plan contexts")
        table = nav.compute_final_scores(nav.create_scene_aggregators(pairs, table, self.sampling))
        if len(table) != len(rows) or not np.isfinite(table.score).all():
            raise ValueError("Missing native score")
        table["epdms"] = 100 * table.score
        return table, pairs


def summarize(table):
    return {"epdms": float(table.epdms.mean()), "ade_m": float(table.ade_m.mean()),
            "fde_m": float(table.fde_m.mean()), "components": {k: float(table[k].mean()) for k in METRICS}}


def detail_rows(arm, table):
    return table.assign(arm=arm)[["arm", "token", "log_name", "drive", "epdms", "ade_m", "fde_m", *METRICS]]


def run():
    final = OUT / "final_signed.json"
    stable = OUT / "scene-two-innovation-v1/stable-plans.json"
    previous = read(OUT/"final_results.json")
    stable_ref = read(stable.parent/"stable-results.json")
    if digest(final) != previous["signed_sha256"] or digest(stable) != stable_ref["plans"]:
        raise ValueError("Signed trajectories changed")
    native_entries = read(final)["entries"]
    native = {e["token"]:e for e in native_entries}
    entries = [e for e in read(stable)["entries"] if e["stream"] == "final"]
    repaired = {e["token"]:e for e in entries}
    panel = [r for r in read(OUT/"panel.json") if r["role"] == "final"]
    if (len(panel) != len(entries) or len(panel) != len(native_entries) or
            {r["token"] for r in panel} != set(native) or set(native) != set(repaired)):
        raise ValueError("Incompatible final panels")
    replay = Replay()
    all_rows = {k:[] for k in ("seed1","fusion","repaired")}
    for count, r in enumerate(panel,1):
        token, i = r["token"], r["index"]
        if r["timestamp"] != native[token]["cutoff"] or repaired[token]["drive"] != r["physical"]:
            raise ValueError("Mismatched origin")
        e = repaired[token]
        paths = {k:native[token]["predictions"][k]["trajectory"] for k in ("seed1","fusion")}
        paths["repaired"] = e["paths"][e["index"]]
        for name, metrics in replay.score_origin(r["log"], r["physical"], i, token, r["timestamp"], paths).items():
            all_rows[name].append(metrics)
        if count==1 or count%8==0:
            print("Native replay",count,"/",len(panel),flush=True)
    outputs=[]
    result={}
    for arm, rows in all_rows.items():
        table, pairs = replay.aggregate(rows)
        result[arm] = dict(summarize(table), adjacent_pairs=len(pairs))
        if arm!="repaired":
            np.testing.assert_allclose(result[arm]["epdms"], previous["arms"][arm]["epdms"],rtol=0,atol=1e-6)
        else:
            np.testing.assert_allclose(result[arm]["ade_m"],stable_ref["native"]["final"]["ade_m"],rtol=0,atol=1e-6)
        outputs.append(detail_rows(arm, table))
    detail=pd.concat(outputs,ignore_index=True)
    wide=detail.pivot(index=["token","drive"],columns="arm",values="epdms")
    by_drive=(wide.repaired-wide.seed1).groupby(level="drive").agg(["sum","size","mean"])
    picks=np.random.default_rng(20261127).integers(len(by_drive),size=(2000,len(by_drive)))
    boot=by_drive["sum"].to_numpy()[picks].sum(axis=1)/by_drive["size"].to_numpy()[picks].sum(axis=1)
    report=dict(protocol="Equal final-token mean; native non-reactive one-stage NAVSIM v2.2; previous trajectory from each arm separately",
                n=len(panel),drives=len(by_drive),signed_sha256={"original":digest(final),"stable":digest(stable)},
                arms=result,paired_repaired_minus_seed1=dict(by_drive=by_drive["mean"].to_dict(),
                    delta=float((wide.repaired-wide.seed1).mean()),cluster_interval=np.quantile(boot,[.025,.975]).tolist()))
    DEST.mkdir(exist_ok=True)
    detail.to_csv(DEST/"per-window.csv",index=False)
    (DEST/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


def run_telemetry_gap():
    dest = OUT / "telemetry-native-v1"
    publications = read(dest / "publications.json")
    protocol = read(dest / "protocol.json")
    reference = read(dest / "results.json")
    publication_sha = digest(dest / "publications.json")
    if publications["protocol"] != digest(dest/"protocol.json") or reference["publications"] != publication_sha:
        raise ValueError("Native recovery protocol or publications changed")
    expected = {a["tokens"][5]: a["tokens"][4] for a in protocol["anchors"]}
    signed = {e["token"]: e["sha256"] for e in publications["entries"]}
    if (len(expected) != 6 or len({a["drive"] for a in protocol["anchors"]}) != 6 or
            len(publications["entries"]) != 12 or set(signed) != set(expected) | set(expected.values())):
        raise ValueError("Recovery panel differs from the six signed pairs")
    replay = Replay()
    rows = {k: [] for k in ("full", "blind5", "recovered")}
    reference_by_token = {e["token"]: e for e in reference["details"]}
    max_reference_difference_m = 0.
    for anchor in protocol["anchors"]:
        previous_index = None
        for offset in (4, 5):
            token = anchor["tokens"][offset]
            path = dest / (token + ".json")
            if digest(path) != signed[token]:
                raise ValueError("Changed signed token " + token)
            entry = read(path)
            if (entry["token"] != token or entry["offset"] != offset or entry["drive"] != anchor["drive"] or
                    entry["cutoff"] != anchor["timestamps"][offset] or entry["protocol"] != publications["protocol"]):
                raise ValueError("Mismatched driving context")
            if offset == 5 and entry["previous_index"] != previous_index:
                raise ValueError("Common previous plan does not match the signed selection")
            previous_index = entry["arms"]["full"]["index"]
            names = ("full",) if offset == 4 else tuple(rows)
            paths = {k: entry["arms"][k]["paths"][entry["arms"][k]["index"]] for k in names}
            scores = replay.score_origin(anchor["log"], anchor["drive"], entry["index"], token, entry["cutoff"], paths)
            for arm, metrics in scores.items():
                for metric in ("ade_m", "fde_m"):
                    archived = reference_by_token[token]["arms"][arm][metric]
                    difference = abs(float(metrics[metric].iloc[0]) - archived)
                    max_reference_difference_m = max(max_reference_difference_m, difference)
                    # The archived target is rounded to float32 in the car's coordinate system.
                    np.testing.assert_allclose(metrics[metric].iloc[0], archived, atol=1e-5, rtol=0)
            for arm in rows:
                rows[arm].append(scores["full" if offset == 4 else arm])
    results = {}
    details = []
    for arm, frames in rows.items():
        table, _ = replay.aggregate(frames, expected)
        current = table[table.token.isin(expected)]
        if len(current) != 6 or not np.isfinite(current[METRICS].to_numpy()).all():
            raise ValueError("Missing paired metric at recovery")
        results[arm] = summarize(current)
        details.append(detail_rows(arm, current))
    detail = pd.concat(details, ignore_index=True)
    detail["previous_full_token"] = detail.token.map(expected)
    detail.to_csv(dest/"navsim-per-window.csv", index=False)
    report = dict(protocol="OpenScene NAVSIM v2.2 nonreactive one-stage replay at offset 5; equal driving-window mean; "
                           "all arms use the same observed offset-4 plan as adjacent context",
                  protocol_sha256=publications["protocol"], publications_sha256=publication_sha,
                  drives=len(expected), windows=len(expected), previous_full_tokens=expected, arms=results,
                  max_reference_difference_m=max_reference_difference_m)
    (dest/"navsim-results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry-gap", action="store_true", help="score signed recovery arms with common previous plans")
    if parser.parse_args().telemetry_gap:
        run_telemetry_gap()
    else:
        run()
