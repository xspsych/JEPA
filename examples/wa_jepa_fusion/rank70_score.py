"""Evaluate sealed V5 policies on the paired Hard and ordinary panels."""
from collections import Counter
import csv
import math
from pathlib import Path
from unittest.mock import patch

import value70_score as native
from peer_rank_paths import LAB, ROOT, read, sha
from target70_sim import ns


DEST = LAB / "rank70-v5"
ISSUED = DEST / "issued.json"
V3 = native.DEST
REFERENCES = ("A", "v2")
ORDINARY = ("regular", "shard")
TOL = native.TOL
_lookup = native.hard_row


def score_batch(job):
    # On Windows the child imports fresh globals. Set its destination here.
    with patch.object(native.recovery, "DEST", DEST):
        return native.recovery.worker(job)


def hard_row(t, k, stage, digest, cache, stats):
    row = _lookup(t, k, stage, digest, cache, stats)
    if row is None and k:
        # Reuse V3 only with matching prediction SHA, metric signature and token.
        with patch.object(native, "DEST", V3):
            row = _lookup(t, k, stage, digest, cache, stats)
    return row


def controls(rows, issued_arms):
    """Add one locked V2 reference on a local copy, leaving the signed plans untouched."""
    report = native.V2 / "replication.json"
    expected = read(native.V2 / "MANIFEST.json")[report.relative_to(ROOT).as_posix()]
    if sha(report) != expected:
        raise ValueError("V2 reference checksum mismatch")
    archive = read(report)
    if archive["issued"] != sha(native.V2 / "extra-issued.json"):
        raise ValueError("V2 reference was scored against a different bank")
    previous = archive["results"]
    actions = previous["all"]["full_replan"]["actions"]
    if any(previous[p]["full_replan"]["actions"] for p in ORDINARY):
        raise ValueError("Ordinary V2 decisions must equal A for these panels")
    extended = {}
    for token, row in rows.items():
        choice = actions.get(token, 0)
        choices = dict(row["choices"])
        if "v2" in choices and choices["v2"]["action"] != choice:
            raise ValueError(f"V2 action changed for {token}")
        choices["v2"] = {"action": choice}
        extended[token] = dict(row, choices=choices)
    return extended, ["v2", *(arm for arm in issued_arms if arm != "v2")], previous, expected


def paired(candidate, reference):
    """Paired group deltas. Leaving out the largest gain minimizes the remaining mean."""
    delta = [float(x-y) for x, y in zip(candidate["details"], reference["details"], strict=True)]
    if len(delta) < 2 or not all(map(math.isfinite, delta)):
        raise ValueError("Expected at least two finite paired scores")
    total = math.fsum(delta)
    if abs(total/len(delta) - (candidate["score"]-reference["score"])) > TOL:
        raise ValueError("Mean paired difference disagrees with aggregate")
    return dict(delta=total/len(delta), groups=delta, wins=sum(x > TOL for x in delta),
                losses=sum(x < -TOL for x in delta), ties=sum(abs(x) <= TOL for x in delta),
                leave_one_out_min=(total-max(delta))/(len(delta)-1),
                leave_one_out_max=(total-min(delta))/(len(delta)-1))


def hard_losses(data, candidate, reference):
    # The four hard metrics are local to each simulation, before joint comfort/weighting.
    lost = {key: [] for key in native.panel.HARD_KEYS}
    for token in sorted(candidate.keys() | reference.keys()):
        a, b = candidate.get(token, 0), reference.get(token, 0)
        if a == b:
            continue
        new, old = data[token][a].iloc[0], data[token][b].iloc[0]
        for key in lost:
            if float(new[key]) < float(old[key])-1.e-10:
                lost[key].append(token)
    return lost


def compare(results, hard, arm, reference):
    candidate = results["all"][arm]
    base = results["all"][reference]
    out = paired(candidate, base)
    lost = hard_losses(hard, candidate["actions"], base["actions"])
    if reference == "A":
        assert all(set(v) == set(candidate["violations"][k]["lost"]) for k, v in lost.items())
    # V2 and A have identical actions on both ordinary panels (checked in controls).
    ordinary = {name: results[name][arm]["score"]-results[name][reference]["score"]
                for name in ORDINARY}
    out["ordinary_delta"] = ordinary
    out["lost_by_metric"] = lost
    out["lost"] = {"all": sorted({t for tokens in lost.values() for t in tokens}),
                   **{name: results[name][arm]["lost"] for name in ORDINARY}}
    out["hard_ok"] = not any(out["lost"].values())
    out["ordinary_ok"] = all(x >= -TOL for x in ordinary.values())
    out["nonregression_ok"] = out["hard_ok"] and out["ordinary_ok"]
    out["passed"] = out["nonregression_ok"] and out["delta"] > TOL
    return out


def save_groups(parts, results, comparisons, arms):
    path = DEST / "groups.csv"
    tmp = path.with_suffix(".part")
    scores = results["all"]
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "group", "left", "right", "A", *arms,
                         *(f"{arm}_minus_{ref}" for arm in comparisons for ref in REFERENCES)])
        n = 0
        for fold in ("pilot", "additional", "confirm-roster"):
            for i, (left, right) in enumerate(parts[fold], 1):
                writer.writerow([fold, i, left, right, *(scores[a]["details"][n] for a in ("A", *arms)),
                                 *(by_ref[ref]["groups"][n] for by_ref in comparisons.values()
                                   for ref in REFERENCES)])
                n += 1
        assert n == 22
    tmp.replace(path)
    return sha(path)


def main():
    with patch.object(native, "DEST", DEST), patch.object(native, "ISSUED", ISSUED):
        source, submitted, digest, bank = native.load_issue()
    rows, arms, previous, v2_sha = controls(source, submitted)
    parts, paths = native.groups_and_paths(rows)
    native.initialize()
    panel = native.panel
    panel.nav, panel.official, panel.sample = ns.nav, ns.official, ns.simulator.proposal_sampling
    stats, results = Counter(), {}
    with patch.object(native, "DEST", DEST), patch.object(native, "hard_row", hard_row), \
            patch.object(native, "score_batch", score_batch):
        hard = native.hard_data(rows, paths, stats)
    print("Hard row sources", dict(stats), flush=True)
    for label, groups in parts.items():
        subset = {t: hard[t] for roots, pairs in groups.items() for pair in (roots, *pairs) for t in pair}
        with patch.object(panel, "groups", return_value=groups):
            results[label] = native.measure(label, subset, rows, arms, groups)
    with patch.object(native, "DEST", DEST):
        for label in ORDINARY:
            results[label] = native.measure(label, native.regular_data(rows, label), rows, arms)
    native.reconcile(results, arms)
    for label, values in results.items():
        for name, key in (("A", "A"), ("v2", "full_replan")):
            ref, cur = previous[label][key], values[name]
            assert cur["actions"] == ref["actions"] and set(cur["lost"]) == set(ref["lost"])
            assert abs(cur["score"]-ref["score"]) < TOL and cur["hard_pass"] == ref["hard_pass"]
            if label in parts:
                assert all(abs(x-y) < TOL for x, y in zip(cur["details"], ref["details"], strict=True))
    if sha(ISSUED) != digest:
        raise ValueError("Policy issue changed during evaluation")
    comparisons = {arm: {ref: compare(results, hard, arm, ref) for ref in REFERENCES}
                   for arm in arms if arm not in REFERENCES}
    passed = [arm for arm, rows_by_ref in comparisons.items() if rows_by_ref["A"]["passed"]]
    both = [arm for arm in passed if comparisons[arm]["v2"]["passed"]]
    csv_sha = save_groups(parts, results, comparisons, arms)
    ns.write_json(DEST / "results.json", dict(results=results, source=sha(Path(__file__)),
        native_source=sha(Path(native.__file__)), issued=digest, bank=bank, hard_cache=dict(stats),
        comparisons=comparisons, passed_screen=passed, passed_both=both, groups_csv=csv_sha,
        reference_v2=v2_sha))
    print("Passed vs A", passed, "Passed vs both", both, flush=True)


if __name__ == "__main__":
    main()
