"""Replay sealed policies on the twelve additional development drives only."""
from collections import Counter
import csv
import math
import os
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import distill70_score as scoring
from peer_rank_paths import A, HARD, LAB, ROOT, read, sha

native, base, ns = scoring.native, scoring.base, scoring.ns
PANEL = ROOT / "refine-logs/wa-jepa-qinmeng/navhard-recovery/cross-thread-v6/panel.json"
OUT = LAB / "social70-v2/panel"
ISSUED = OUT / "issued.json"
ARCHIVE = A / "paired_reactive_epdms.csv"
V5 = "combined_repair"
REFS = ("A", V5)
TOL = native.TOL


def verify(folder, refs):
    for name, expected in refs.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f"Input checksum mismatch: {name}")


def roster():
    spec = read(PANEL)
    verify(ROOT, spec["provenance"])
    selected = spec["selected"]
    stages, official = ns.split()
    logs = read(HARD / "original-image-manifest.json")
    peer = set(read(LAB / "peer-ranking-v5/issued.json")["training"]["training_drives"])
    prior = read(LAB / "rank70-v5/issued.json")["rows"]
    drive = lambda t: "_".join(logs[t]["log"].split("_")[:2])
    excluded = {drive(t) for t, r in prior.items() if r["panel"] == "hard" and r["stage"] == 0}
    excluded.update(s["drive"] for s in read(LAB / "value70-v3/roster.json")["samples"])
    parts = dict(all={}, peer_overlap={}, peer_disjoint={})
    tokens = []
    for entry in selected:
        roots = tuple(entry["roots"])
        pairs = official[roots]
        group = [t for pair in (roots, *pairs) for t in pair]
        d = entry["drive"]
        if ({drive(t) for t in roots} != {d} or d in excluded
                or entry["peer_training"] != (d in peer) or len(group) != entry["windows"]):
            raise ValueError(f"Invalid group or drive assignment: {roots}")
        excluded.add(d)
        parts["all"][roots] = pairs
        parts["peer_overlap" if d in peer else "peer_disjoint"][roots] = pairs
        tokens.extend(group)
    if [len(p) for p in parts.values()] != [12, 8, 4] or len(tokens) != 294 or len(set(tokens)) != 294:
        raise ValueError("Unexpected development panel")
    return selected, parts, tokens, ns.read_predictions(A, stages)


def validate(issue, tokens, predictions):
    verify(OUT, issue["refs"])
    rows, arms = issue["rows"], issue["arms"]
    if list(rows) != tokens or V5 not in arms or "A" in arms or len(arms) != len(set(arms)):
        raise ValueError("Unexpected token order or policy names")
    np = ns.nav.np
    with np.load(OUT / "inputs.npz", allow_pickle=False) as bank, np.load(OUT / "prior.npz", allow_pickle=False) as prior:
        if list(bank["token"]) != tokens or list(prior["token"]) != tokens:
            raise ValueError("Inputs and V5 must match the panel order")
        curves, actions = bank["paths"], prior["action"]
    if curves.shape != (294, 25, 8, 3) or not np.isfinite(curves).all() or actions.shape != (294,):
        raise ValueError("Invalid bank or V5 predictions")
    for j, (t, row) in enumerate(rows.items()):
        if (row["panel"] != "hard" or (row["stage"], row["paths"][0], row["source"]) != predictions[t]
                or row["paths"] != curves[j].tolist() or set(row["choices"]) != set(arms)
                or row["choices"][V5]["action"] != actions[j]):
            raise ValueError(f"Changed baseline, candidate bank or controls for {t}")
        for arm, choice in row["choices"].items():
            k = choice["action"]
            if type(k) is not int or not 0 <= k < 25:
                raise ValueError(f"Invalid action for {arm}/{t}")
    return rows, arms


def score_batch(job):
    # Windows workers import the module again, so redirect the writer inside each worker.
    with patch.object(native.recovery, "DEST", OUT):
        return native.recovery.worker(job)


def check_baseline(groups, baseline):
    """Independently recover group scores and hard passes from archived A scores."""
    tokens = {t for roots, pairs in groups.items() for pair in (roots, *pairs) for t in pair}
    with ARCHIVE.open(encoding="utf-8", newline="") as stream:
        a = {r["token"]: r for r in csv.DictReader(stream) if r["token"] in tokens}
    old = []
    for roots, pairs in groups.items():
        score = 0.
        for i, parent in enumerate(roots):
            children = [a[pair[i]] for pair in pairs]
            total = math.fsum(float(row["weight"]) for row in children)
            weighted = math.fsum(float(row["weight"]) * float(row["score"]) for row in children)
            score += 50 * float(a[parent]["score"]) * weighted / total
        old.append(score)
    passed = sum(all(float(a[t][key]) >= 1.-1.e-10 for key in native.panel.HARD_KEYS) for t in tokens)
    error = max(abs(x-y) for x, y in zip(old, baseline["details"], strict=True))
    if error > TOL or passed != baseline["hard_pass"]:
        raise ValueError("A disagrees with the archived group scores or hard pass count")
    return dict(details=old, score=math.fsum(old)/len(old), hard_pass=passed, max_abs_error=error)


def compare(results, data, arm, ref):
    paired, losses, lost = {}, {}, {}
    for name, policies in results.items():
        new, old = policies[arm], policies[ref]
        paired[name] = base.paired(new, old)
        losses[name] = base.hard_losses(data, new["actions"], old["actions"])
        lost[name] = sorted({t for tokens in losses[name].values() for t in tokens})
        if ref == "A" and any(set(tokens) != set(new["violations"][key]["lost"])
                              for key, tokens in losses[name].items()):
            raise ValueError(f"Hard metric mismatch on {name}/{arm}")
    return dict(**paired["all"], paired_by_panel=paired, lost_by_metric=losses["all"],
                lost_by_panel=losses, lost=lost, hard_ok=not any(lost.values()))


def save_groups(selected, scores, comparisons):
    path = OUT / "groups.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "drive", "peer_training", "windows", "left", "right", *scores,
                         *(f"{arm}_minus_{ref}" for arm in comparisons for ref in REFS)])
        for i, entry in enumerate(selected):
            writer.writerow([i+1, entry["drive"], entry["peer_training"], entry["windows"], *entry["roots"],
                             *(m["details"][i] for m in scores.values()),
                             *(c[ref]["groups"][i] for c in comparisons.values() for ref in REFS)])
    return sha(path)


def main():
    files = [ISSUED, PANEL, ARCHIVE, OUT / "inputs.npz", OUT / "prior.npz", OUT / "PROTOCOL.md",
             Path(__file__), *(Path(m.__file__) for m in (scoring, base, native, native.panel, native.recovery, ns))]
    provenance = {p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in files}
    issue = read(ISSUED)
    selected, parts, tokens, predictions = roster()
    native.initialize()
    rows, arms = validate(issue, tokens, predictions)
    paths = {t: HARD / file for stage in (1, 2)
             for t, file in read(HARD / f"stage{stage}-cache.json")["paths"].items() if t in rows}
    panel = native.panel
    panel.nav, panel.official, panel.sample = ns.nav, ns.official, ns.simulator.proposal_sampling
    stats, results = Counter(), {}
    with patch.object(native, "DEST", OUT), patch.object(native, "score_batch", score_batch):
        data = native.hard_data(rows, paths, stats)
    print("Hard row sources", dict(stats), flush=True)
    for label, groups in parts.items():
        subset = {t: data[t] for roots, pairs in groups.items() for pair in (roots, *pairs) for t in pair}
        with patch.object(panel, "groups", return_value=groups):
            results[label] = native.measure(label, subset, rows, arms, groups)
    # A reused the local evaluator's exact-endpoint retry. Expose that same caveat on every arm.
    repaired = {(t, k) for t, options in data.items() for k, df in enumerate(options) if df is not None
                and ((OUT / "native" / str(k) if k else A) / "endpoint-repairs" / (t + ".json")).is_file()}
    for item in results["all"].values():
        item["endpoint_repairs"] = [t for t in tokens if (t, item["actions"].get(t, 0)) in repaired]
    baseline = check_baseline(parts["all"], results["all"]["A"])
    for label in ("peer_overlap", "peer_disjoint"):
        indices = [i for i, roots in enumerate(parts["all"]) if roots in parts[label]]
        for arm, item in results[label].items():
            for key in ("details", "tracked_details"):
                if any(abs(results["all"][arm][key][i]-v) > TOL
                       for i, v in zip(indices, item[key], strict=True)):
                    raise ValueError(f"Subgroup mismatch on {label}/{arm}")
    comparisons = {arm: {ref: compare(results, data, arm, ref) for ref in REFS} for arm in arms}
    primary = compare(results, data, "reactive_mean", "blind_1717")
    verify(ROOT, provenance)
    verify(OUT, issue["refs"])
    csv_sha = save_groups(selected, results["all"], comparisons)
    report = dict(issued=sha(ISSUED), panel=sha(PANEL), source=sha(Path(__file__)), provenance=provenance,
                  hard_cache=dict(stats), groups_csv=csv_sha, selected=selected, baseline_audit=baseline,
                  results=results, comparisons=comparisons, reactive_mean_minus_blind_1717=primary)
    ns.write_json(OUT / "results.json", report)
    print("Verified A", baseline["score"], "primary delta", primary["delta"], flush=True)


if __name__ == "__main__":
    main()
