"""Reconcile both full local NAVHARD scores with the 225 paired scenario groups."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time

from navhard_score import DEFAULT_RUN, split, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def combined_score(first, second):
    return mean(a * b for a, b in zip(first, second, strict=True))


def summarize_arm(directory, stages, groups):
    report = read_json(directory / "reactive_epdms.json")
    if not report["complete"] or report["reactive_scores"] != [450, 5462] or report["complete_groups"] != 225:
        raise ValueError(f"Paired results are incomplete in {directory}")
    with (directory / "paired_reactive_epdms.csv").open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    table = {r["token"]: r for r in data}
    if len(data) != 5912 or table.keys() != stages[0] | stages[1]:
        raise ValueError("Invalid score table coverage")
    scores = {}
    for (a, b), branches in groups.items():
        first = [float(table[t]["score"]) for t in (a, b)]
        second = []
        for side in zip(*branches, strict=True):
            weights = [float(table[t]["weight"]) for t in side]
            if not math.isclose(sum(weights), 1., abs_tol=1e-8):
                raise ValueError(f"Invalid second-stage weights at {a}/{b}")
            second.append(sum(w * float(table[t]["score"]) for w, t in zip(weights, side, strict=True)) / sum(weights))
        scores[a, b] = (mean(first), mean(second), combined_score(first, second))
    metrics = {key: 100 * mean(row[i] for row in scores.values())
               for i, key in enumerate(("stage_one", "stage_two", "combined"))}
    for key, value in metrics.items():
        official = 100 * report["epdms"][key]["score"]
        if not math.isclose(value, official, abs_tol=1e-9):
            raise ValueError(f"Manual and official aggregation disagree for {directory}/{key}")
    predictions = {}
    for i, stage in enumerate(("one", "two")):
        with (directory / f"stage_{stage}.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(row) for row in stream]
        if len(rows) != len(stages[i]) or {r["token"] for r in rows} != stages[i]:
            raise ValueError("Incomplete or duplicate trajectories")
        predictions.update((r["token"], r) for r in rows)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (directory / name for name in ("stage_one.jsonl", "stage_two.jsonl", "paired_reactive_epdms.csv",
                                              "inference_contract.json", "reactive_epdms.json"))}
    repaired = set(report.get("upstream_invalid_recovered_at_exact_endpoint", {}))
    if repaired - table.keys():
        raise ValueError("Unknown window in numeric endpoint recovery ledger")
    return metrics, predictions, scores, hashes, repaired


def compare(root=DEFAULT_RUN):
    stages, groups = split()
    baseline, base_rows, base_scores, base_hashes, base_repaired = summarize_arm(root, stages, groups)
    avoidance, aux_rows, aux_scores, aux_hashes, aux_repaired = summarize_arm(root / "road-aux", stages, groups)
    affected = set()
    counts = {}
    for stage, tokens in zip(("one", "two"), stages, strict=True):
        decisions = Counter(aux_rows[t]["candidate_index"] for t in tokens)
        changed = {t for t in tokens if aux_rows[t]["poses"] != base_rows[t]["poses"]}
        if any(aux_rows[t]["candidate_index"] == 0 for t in changed):
            raise ValueError("Default action does not match baseline")
        affected.update(changed)
        counts[stage] = dict(windows=len(tokens), decisions=dict(decisions), changed_trajectories=len(changed),
                             reasons=dict(Counter(aux_rows[t]["reason"] for t in tokens)))
    group_rows = []
    for (a, b), pairs in groups.items():
        members = {a, b, *(t for p in pairs for t in p)}
        touched = affected.intersection(members)
        base = 100 * base_scores[a, b][2]
        aux = 100 * aux_scores[a, b][2]
        if not touched and abs(base - aux) > 1e-9:
            raise ValueError(f"Unaffected group scores differ at {a}/{b}")
        group_rows.append(dict(first=a, previous=b, baseline=base, avoidance=aux,
                               difference=aux-base, changed_tokens=sorted(touched),
                               endpoint_retry=bool(members & (base_repaired | aux_repaired))))
    old = read_json(root.parent / "motion-plan-v1/road-decisions.json")["rows"]
    reviewed = {r["token"] for r in old if r["group"] != "stable"}
    trigger_tokens = {r["token"] for r in old if r["group"] != "stable" and r["baseline"] != r["indices"]["road_yield"]}
    originals = read_json(root / "original-image-manifest.json")
    def drive(token):
        return "_".join(originals[token]["log"].split("_")[:2])
    trigger_drives = {drive(t) for t in trigger_tokens & stages[0]}
    sensitivity = {}
    for name, retained in [
        ("without_previously_reviewed_origins", [r for r in group_rows if not {r["first"], r["previous"]} & reviewed]),
        ("without_prior_trigger_drives", [r for r in group_rows if not {drive(r["first"]), drive(r["previous"])} & trigger_drives]),
        ("both_arms_without_endpoint_retry", [r for r in group_rows if not r["endpoint_retry"]]),
    ]:
        sensitivity[name] = dict(groups=len(retained), baseline=mean(r["baseline"] for r in retained),
                                 avoidance=mean(r["avoidance"] for r in retained),
                                 delta_points=mean(r["difference"] for r in retained))
    result = dict(windows=5912, pairs=225, scale=100, baseline=baseline, annotation_assisted_avoidance=avoidance,
                  delta_points={k: avoidance[k] - v for k, v in baseline.items()}, decisions=counts,
                  changed_groups=sum(bool(r["changed_tokens"]) for r in group_rows),
                  improved_groups=sum(r["difference"] > 1e-9 for r in group_rows),
                  worsened_groups=sum(r["difference"] < -1e-9 for r in group_rows),
                  previously_reviewed_originals=len(reviewed & stages[0]),
                  previous_avoidance_triggers_on_this_split=sorted(trigger_tokens & stages[0]),
                  endpoint_retry_windows=dict(baseline=len(base_repaired), avoidance=len(aux_repaired)),
                  descriptive_sensitivity=sensitivity,
                  hashes=dict(baseline=base_hashes, avoidance=aux_hashes),
                  affected_groups=[r for r in group_rows if r["changed_tokens"]])
    write_json(root / "paired-comparison.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("hashes", "affected_groups")}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wait", action="store_true", help="Follow the local evaluators through both full aggregates.")
    if cli.parse_args().wait:
        previous = None
        while True:
            reports = [read_json(directory / "reactive_epdms.json") for directory in (DEFAULT_RUN, DEFAULT_RUN / "road-aux")]
            coverage = [tuple(r["reactive_scores"]) for r in reports]
            checkpoint = [sum(counts) // 250 for counts in coverage]
            if checkpoint != previous:
                print("Local scores (original, synthetic):", coverage, flush=True)
                previous = checkpoint
            if all(r["complete"] for r in reports):
                break
            time.sleep(30)
    compare()
