"""Score B on the original 22 Hard groups and both ordinary panels."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from peer_rank_paths import LAB, ROOT, read, sha
from social70_repeat_score import H, V6, OUT as PREVIOUS, parent as SOCIAL, scoring
from social70_panel_score import verify

OUT = LAB / "query70-b"
V5 = "combined_repair"
BASE = "baseline"
PRIMARY = "attention"
CONTROLS = {"A": "A", V5: V5, BASE: "blind_1717"}
HISTORY = (PREVIOUS, SOCIAL, H / "contrast", H / "repair", H, V6, *scoring.HISTORY)


def validate(issue, old, size):
    """Match every candidate to the signed previous issue, including unselected paths."""
    rows, arms = issue["rows"], issue["arms"]
    required = {BASE, PRIMARY} | ({V5} if size == 294 else set())
    if not required <= set(arms) or "A" in arms or len(arms) != len(set(arms)):
        raise ValueError("Missing or duplicate policies")
    if len(rows) != size or list(rows) != list(old["rows"]):
        raise ValueError("Token roster or order changed")
    for t, r in rows.items():
        prev = old["rows"][t]
        if len(r["paths"]) != 25 or any(r[k] != prev[k] for k in ("panel", "fold", "stage", "source", "paths")):
            raise ValueError(f"Trajectory bank or observation changed at {t}")
        if set(r["choices"]) != set(arms):
            raise ValueError(f"Invalid policy roster at {t}")
        for arm, pick in r["choices"].items():
            k = pick["action"]
            if type(k) is not int or not 0 <= k < 25:
                raise ValueError(f"Invalid action for {t}/{arm}")
        if r["choices"][BASE]["action"] != prev["choices"][CONTROLS[BASE]]["action"]:
            raise ValueError(f"Baseline differs from blind_1717 at {t}")
        if size == 294 and r["choices"][V5]["action"] != prev["choices"][V5]["action"]:
            raise ValueError(f"Changed V5 for {t}")


def preflight(out, previous, size):
    manifest = read(SOCIAL / "MANIFEST.json")
    refs = {}
    for name in ("issued.json", "results.json", "groups.csv"):
        key = (previous / name).relative_to(ROOT).as_posix()
        refs[key] = manifest[key]
    verify(ROOT, refs)
    old, report = read(previous / "issued.json"), read(previous / "results.json")
    if report["issued"] != sha(previous / "issued.json") or report["groups_csv"] != sha(previous / "groups.csv"):
        raise ValueError("Previous scores are not linked to the frozen social issue")
    current = out / "issued.json"
    digest = sha(current)
    issue = read(current)
    verify(out, issue["refs"])
    validate(issue, old, size)
    # The B protocol retains every V5 override for every issued strategy.
    for token, row in issue["rows"].items():
        label = "all" if row["panel"] == "hard" else row["panel"]
        v5 = report["results"][label][V5]["actions"].get(token, 0)
        if v5 and any(pick["action"] != v5 for pick in row["choices"].values()):
            raise ValueError(f"V5 priority violated at {token}")
    refs[current.relative_to(ROOT).as_posix()] = digest
    verify(ROOT, refs)
    print("Verified", size, "windows,", size*25, "trajectories and baseline actions", flush=True)
    return issue, old, report, refs


def audit(results, prior):
    """Require exact score and action reproduction before publishing a B result."""
    if results.keys() != prior["results"].keys():
        raise ValueError("Changed comparison panels")
    verified = {}
    for label, models in results.items():
        verified[label] = {}
        for arm, archived in CONTROLS.items():
            new, old = models[arm], prior["results"][label][archived]
            for key in ("score", "actions", "hard_pass", "lost", "violations", "details", "components",
                        "tracked_score", "tracked_details", "window_deltas"):
                if new.get(key) != old.get(key):
                    raise ValueError(f"Control mismatch on {label}/{arm}/{key}")
            verified[label][arm] = new["score"]
    return verified


def batch(job):
    # Windows workers import this module afresh. All cache writes belong to B.
    with patch.object(scoring.native.recovery, "DEST", OUT):
        return scoring.native.recovery.worker(job)


def evaluate():
    # Collect the additional comparison while the evaluator holds the native rows.
    # Each ordinary panel must use its own baseline actions, just as Hard does.
    relative, compare = {}, scoring.compare

    def capture(results, data, arm, ref):
        if ref == "A":
            relative[arm] = compare(results, data, arm, BASE)
        return compare(results, data, arm, ref)

    with patch.object(scoring, "OUT", OUT), patch.object(scoring, "HISTORY", HISTORY), \
            patch.object(scoring, "score_batch", batch), patch.object(scoring, "compare", capture):
        parts, arms, report = scoring.evaluate()
    for arm, by_ref in report["comparisons"].items():
        by_ref[BASE] = relative[arm]
    report["passed_vs_baseline"] = [arm for arm, c in relative.items() if c["passed"]]
    return parts, arms, report


def main(check_only=False):
    issue, _, prior, refs = preflight(OUT, PREVIOUS, 708)
    if check_only:
        return
    parts, arms, report = evaluate()
    report["control_audit"] = audit(report["results"], prior)
    verify(ROOT, refs)
    verify(OUT, issue["refs"])
    if report["issued"] != sha(OUT / "issued.json"):
        raise ValueError("B issue changed during evaluation")
    engine = scoring.base
    with patch.object(engine, "DEST", OUT), patch.object(engine, "REFERENCES", (*scoring.REFERENCES, BASE)):
        report["groups_csv"] = engine.save_groups(parts, report["results"], report["comparisons"], arms)
    report.update(source=sha(Path(__file__)), engine=sha(Path(scoring.__file__)), provenance=refs,
                  baseline_reference=CONTROLS[BASE], verified_trajectories=708*25)
    scoring.ns.write_json(OUT / "results.json", report)
    print("Attention minus baseline", report["comparisons"][PRIMARY][BASE]["delta"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate the issue without running the evaluator")
    main(parser.parse_args().check_only)
