"""Score B on the separate 12-drive/294-window development panel."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import query70_score as main_score
import social70_panel_score as panel
from peer_rank_paths import A, HARD, ROOT, sha

scoring, native, ns = panel.scoring, panel.native, panel.ns
OUT = main_score.OUT / "panel"
PREVIOUS = panel.OUT
REFS = (*panel.REFS, main_score.BASE)


def batch(job):
    with patch.object(native.recovery, "DEST", OUT):
        return native.recovery.worker(job)


def replay(rows, arms, parts):
    paths = {t: HARD / file for stage in (1, 2)
             for t, file in panel.read(HARD / f"stage{stage}-cache.json")["paths"].items() if t in rows}
    engine = native.panel
    engine.nav, engine.official, engine.sample = ns.nav, ns.official, ns.simulator.proposal_sampling
    stats, results = Counter(), {}
    with patch.object(scoring, "HISTORY", (PREVIOUS,)), patch.object(native, "DEST", OUT), \
            patch.object(native, "hard_row", scoring.hard_row), patch.object(native, "score_batch", batch):
        data = native.hard_data(rows, paths, stats)
    print("Hard row sources", dict(stats), flush=True)
    for label, groups in parts.items():
        subset = {t: data[t] for roots, pairs in groups.items() for pair in (roots, *pairs) for t in pair}
        with patch.object(engine, "groups", return_value=groups):
            results[label] = native.measure(label, subset, rows, arms, groups)
        if label != "all":
            indices = [i for i, roots in enumerate(parts["all"]) if roots in groups]
            for arm, item in results[label].items():
                for key in ("details", "tracked_details"):
                    if any(abs(results["all"][arm][key][i]-v) > native.TOL
                           for i, v in zip(indices, item[key], strict=True)):
                        raise ValueError(f"Subgroup mismatch on {label}/{arm}/{key}")
    repaired = set()
    for t, options in data.items():
        for k, df in enumerate(options):
            if df is None:
                continue
            roots = (OUT / "native" / str(k), PREVIOUS / "native" / str(k)) if k else (A,)
            if any((root / "endpoint-repairs" / (t+".json")).is_file() for root in roots):
                repaired.add((t, k))
    for arm, item in results["all"].items():
        item["endpoint_repairs"] = [t for t in rows if (t, item["actions"].get(t, 0)) in repaired]
        if item["hard_pass"] != sum(results[p][arm]["hard_pass"] for p in ("peer_overlap", "peer_disjoint")):
            raise ValueError(f"Hard pass counts do not reconcile for {arm}")
    comparisons = {arm: {ref: panel.compare(results, data, arm, ref) for ref in REFS} for arm in arms}
    return results, comparisons, dict(stats)


def main(check_only=False):
    issue, previous, prior, refs = main_score.preflight(OUT, PREVIOUS, 294)
    selected, parts, tokens, predictions = panel.roster()
    if selected != prior["selected"] or list(issue["rows"]) != tokens or sha(panel.PANEL) != prior["panel"]:
        raise ValueError("Changed panel selection or token order")
    if check_only:
        return
    files = [panel.PANEL, panel.ARCHIVE, PREVIOUS / "inputs.npz", PREVIOUS / "prior.npz",
             *(Path(module.__file__) for module in (main_score, panel, scoring, native, native.panel, ns))]
    refs.update({f.resolve().relative_to(ROOT).as_posix(): sha(f) for f in files})
    native.initialize()
    # Validate the archived inputs and V5 against which preflight checked all B paths and actions.
    panel.validate(previous, tokens, predictions)
    results, comparisons, stats = replay(issue["rows"], issue["arms"], parts)
    controls = main_score.audit(results, prior)
    baseline = panel.check_baseline(parts["all"], results["all"]["A"])
    panel.verify(ROOT, refs)
    panel.verify(OUT, issue["refs"])
    with patch.object(panel, "OUT", OUT), patch.object(panel, "REFS", REFS):
        csv_sha = panel.save_groups(selected, results["all"], comparisons)
    report = dict(issued=sha(OUT / "issued.json"), panel=sha(panel.PANEL), source=sha(Path(__file__)),
                  provenance=refs, hard_cache=stats, groups_csv=csv_sha, selected=selected,
                  baseline_audit=baseline, control_audit=controls, baseline_reference=main_score.CONTROLS["baseline"],
                  verified_trajectories=294*25, results=results, comparisons=comparisons)
    ns.write_json(OUT / "results.json", report)
    print("Attention minus baseline", comparisons[main_score.PRIMARY][main_score.BASE]["delta"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate the issue without running the evaluator")
    main(parser.parse_args().check_only)
