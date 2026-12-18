"""Score issued V6 actions with locked V2/V5 controls and the local native evaluator."""
from collections import Counter
from pathlib import Path
import pickle
from unittest.mock import patch

import rank70_score as base
from peer_rank_paths import LAB, ROOT, checksum, read, sha
from target70_sim import ns

native = base.native
OUT = LAB / "distill70-v6"
V5 = LAB / "rank70-v5"
HISTORY = (V5 / "rescue", V5 / "comfort", V5)
REFERENCES = ("A", "v2", "v2_guarded", "combined_repair")
PANELS = ("all", *base.ORDINARY)
FPD = ROOT / "refine-logs/wa-jepa-qinmeng/navhard-recovery/fpd-gap-audit/paired.json"
TOL = native.TOL


def controls(rows, submitted):
    """Verify any supplied controls and add missing ones after the issue has been sealed."""
    rows, arms, _, v2_sha = base.controls(rows, submitted)
    seal = read(V5 / "MANIFEST.json")
    folder = V5 / "rescue"
    for path in (folder / "issued.json", folder / "results.json"):
        if sha(path) != seal[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"V5 reference changed: {path}")
    archive = read(folder / "results.json")
    prior = read(folder / "issued.json")["rows"]
    if archive["issued"] != sha(folder / "issued.json") or prior.keys() != rows.keys():
        raise ValueError("V5 references do not match the declared evaluation roster")
    for t, row in rows.items():
        if row["paths"] != prior[t]["paths"]:
            raise ValueError(f"Different V5 trajectory bank for {t}")
        for name in REFERENCES[1:]:
            expected = prior[t]["choices"][name]["action"]
            saved = row["choices"].setdefault(name, {"action": expected})
            if saved["action"] != expected:
                raise ValueError(f"Changed control {name} for {t}")
    tests = [a for a in arms if a not in REFERENCES]
    return rows, [*REFERENCES[1:], *tests], archive["results"], v2_sha


def score_batch(job):
    # Windows worker processes reimport this module with fresh globals.
    with patch.object(native.recovery, "DEST", OUT):
        return native.recovery.worker(job)


def hard_row(t, k, stage, digest, cache, stats):
    args = t, k, stage, digest, cache, stats
    hit = base.hard_row(*args)
    if hit is not None:
        return hit
    for folder in HISTORY:
        with patch.object(native, "DEST", folder):
            hit = base._lookup(*args)
        if hit is not None:
            return hit
    return None


def ordinary_rows(rows, label):
    # Keep historical caches read-only. Only pass misses to the native V1/V2 lookup.
    pending, cached = {}, {}
    for t, row in rows.items():
        if row["panel"] != label:
            continue
        missing = {}
        for k in {c["action"] for c in row["choices"].values()} - {0}:
            for folder in (*HISTORY, base.V3):
                file = folder / "regular" / str(k) / (t + ".pkl")
                if not file.is_file():
                    continue
                pack = pickle.loads(file.read_bytes())
                if pack["sha"] != checksum(row["paths"][k]):
                    continue
                df = pack["row"]
                if list(df.token) != [t] or not df.iloc[0].valid:
                    raise ValueError(f"Invalid replay row: {file}")
                cached[t, k] = df
                break
            else:
                missing[k] = {"action": k}
        pending[t] = dict(row, choices=missing)
    with patch.object(native, "DEST", OUT):
        data = native.regular_data(pending, label)
    for (t, k), frame in cached.items():
        data[t][k] = frame
    return data


def compare(results, data, arm, reference):
    """Each panel has its own comparison trajectory, even on the ordinary splits."""
    out = base.paired(results["all"][arm], results["all"][reference])
    lost, metrics = {}, {}
    for name in PANELS:
        new, old = results[name][arm], results[name][reference]
        per_metric = base.hard_losses(data[name], new["actions"], old["actions"])
        metrics[name] = per_metric
        lost[name] = sorted({t for tokens in per_metric.values() for t in tokens})
        if reference == "A" and lost[name] != new["lost"]:
            raise ValueError(f"Hard metric aggregation mismatch for {arm} on {name}")
    ordinary = {p: results[p][arm]["score"] - results[p][reference]["score"]
                for p in base.ORDINARY}
    soft = {p: {k: results[p][arm]["components"][k] - results[p][reference]["components"][k]
                for k in ("ego_progress", "two_frame_extended_comfort")} for p in base.ORDINARY}
    hard_ok = not any(lost.values())
    ordinary_ok = min(ordinary.values()) >= -TOL
    soft_ok = all(x >= -TOL for v in soft.values() for x in v.values())
    out.update(ordinary_delta=ordinary, ordinary_soft_delta=soft, ordinary_soft_ok=soft_ok,
               lost_by_metric=metrics["all"], lost_by_panel=metrics, lost=lost,
               hard_ok=hard_ok, ordinary_ok=ordinary_ok, nonregression_ok=hard_ok and ordinary_ok,
               passed=hard_ok and ordinary_ok and out["delta"] > TOL)
    return out


def first_pairs(groups, hard, scores):
    """Separate legacy diagnostic. These truncated groups never enter the main evaluation."""
    if not FPD.is_file():
        return {"available": False, "reason": "No archived first-pair comparison"}
    official = {roots: i for i, roots in enumerate(ns.split()[1])}
    archived = {r["group"]: r for r in read(FPD)["detail"]}
    selected = {roots: pairs[:1] for roots, pairs in groups.items() if official[roots] in archived}
    if not selected:
        return {"available": False, "reason": "No overlapping groups"}
    ids = [official[pair] for pair in selected]
    data = {t: hard[t] for pair, branches in selected.items() for t in (*pair, *branches[0])}
    results = {a: [archived[i]["scores"][field] for i in ids]
               for a, field in (("FPD_release", "released"), ("FPD_fixed", "fixed_top1"))}
    with patch.object(native.panel, "groups", return_value=selected):
        for arm, result in scores.items():
            _, _, values = native.panel.evaluate_hard(data, result["actions"])
            results[arm] = values
    for i, x in zip(ids, results["A"], strict=True):
        if abs(x - archived[i]["scores"]["qinmeng"]) > TOL:
            raise ValueError(f"Archived first-pair control mismatch for group {i}")
    return dict(available=True, scope="First child pair only, historical diagnostic",
                archive=sha(FPD), groups=ids, windows=len(data), details=results,
                scores={k: sum(v) / len(v) for k, v in results.items()})


def evaluate():
    with patch.object(native, "DEST", OUT), patch.object(native, "ISSUED", OUT / "issued.json"):
        source, submitted, digest, bank = native.load_issue()
    rows, arms, prior, v2_sha = controls(source, submitted)
    parts, paths = native.groups_and_paths(rows)
    native.initialize()
    panel = native.panel
    panel.nav, panel.official, panel.sample = ns.nav, ns.official, ns.simulator.proposal_sampling
    stats, results = Counter(), {}
    with patch.object(native, "DEST", OUT), patch.object(native, "hard_row", hard_row), \
            patch.object(native, "score_batch", score_batch):
        hard = native.hard_data(rows, paths, stats)
    print("Hard row sources", dict(stats), flush=True)
    data = {"all": hard}
    for label, groups in parts.items():
        subset = {t: hard[t] for roots, pairs in groups.items() for pair in (roots, *pairs) for t in pair}
        with patch.object(panel, "groups", return_value=groups):
            results[label] = native.measure(label, subset, rows, arms, groups)
    for label in base.ORDINARY:
        data[label] = ordinary_rows(rows, label)
        results[label] = native.measure(label, data[label], rows, arms)
    native.reconcile(results, arms)
    for label in results:
        for ref in REFERENCES:
            old, cur = prior[label][ref], results[label][ref]
            if (cur["actions"] != old["actions"] or cur["hard_pass"] != old["hard_pass"]
                    or set(cur["lost"]) != set(old["lost"]) or abs(cur["score"]-old["score"]) > TOL):
                raise ValueError(f"Control mismatch on {label}/{ref}")
            if label in parts and any(abs(x-y) > TOL for x, y in zip(old["details"], cur["details"], strict=True)):
                raise ValueError(f"Per-group control mismatch on {label}/{ref}")
    comparisons = {a: {ref: compare(results, data, a, ref) for ref in REFERENCES}
                   for a in arms if a not in REFERENCES}
    passed = [a for a, row in comparisons.items() if row["A"]["passed"]]
    both = [a for a in passed if comparisons[a]["v2"]["passed"]]
    vs_v5 = [a for a in passed if comparisons[a]["combined_repair"]["passed"]]
    strict = [a for a in vs_v5 if comparisons[a]["A"]["ordinary_soft_ok"]
              and comparisons[a]["combined_repair"]["leave_one_out_min"] > TOL]
    truncated = first_pairs(parts["all"], hard, results["all"])
    if sha(OUT / "issued.json") != digest:
        raise ValueError("Policy issue changed during evaluation")
    report = dict(results=results, issued=digest, bank=bank, hard_cache=dict(stats),
                  source=sha(Path(__file__)), native_source=sha(Path(native.__file__)),
                  comparison_source=sha(Path(base.__file__)), reference_v2=v2_sha,
                  reference_v5=sha(V5 / "rescue/results.json"), comparisons=comparisons,
                  passed_screen=passed, passed_both=both, passed_vs_v5=vs_v5,
                  passed_soft_and_leave_one_out=strict, fpd_first_pair=truncated)
    return parts, arms, report


def main():
    parts, arms, report = evaluate()
    with patch.object(base, "DEST", OUT), patch.object(base, "REFERENCES", REFERENCES):
        report["groups_csv"] = base.save_groups(parts, report["results"], report["comparisons"], arms)
    ns.write_json(OUT / "results.json", report)
    print("Passed vs A", report["passed_screen"], "and V5", report["passed_vs_v5"], flush=True)


if __name__ == "__main__":
    main()
