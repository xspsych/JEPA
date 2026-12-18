"""Replay the predictor comparison with the three frozen Peer70 policies."""
import argparse
from pathlib import Path
from unittest.mock import patch

import peer70_score as peer
from peer_rank_paths import LAB, ROOT, read, sha

wide = peer.wide
OUT = LAB / "predict70-v1"
ARCHIVE = peer.OUT
HISTORY = (ARCHIVE, *peer.HISTORY)
PRIMARY = "fpd"
REFERENCE = "history"
GUARD = "no_actors_guard"
CONTROLS = (wide.engine.WA, REFERENCE, GUARD)


def main_worker(job):
    # Windows workers start with fresh module globals. Bind both caches locally.
    with patch.object(wide.native.recovery, "DEST", OUT):
        return wide.native.recovery.worker(job)


def panel_worker(job):
    with patch.object(wide.native.recovery, "DEST", OUT / "panel"):
        return wide.native.recovery.worker(job)


def check_controls(issue, previous):
    if not {PRIMARY, *CONTROLS} <= set(issue["arms"]):
        raise ValueError("Missing predictor or archived policy")
    if list(issue["rows"]) != list(previous["rows"]):
        raise ValueError("Changed predictor evaluation roster")
    for token, row in issue["rows"].items():
        original = previous["rows"][token]
        for name in CONTROLS:
            if row["choices"][name]["action"] != original["choices"][name]["action"]:
                raise ValueError(f"Changed control action at {token}/{name}")


def replay(name, check_only):
    # The existing two-reference adapter handles WA and history. Capture the
    # third comparison while the same per-window native data are available.
    scoring, panel = wide.engine.scoring, wide.engine.panel_score
    compare, save = scoring.compare, scoring.base.save_groups
    relative = {}

    def capture(results, data, arm, ref):
        if ref == "A":
            relative[arm] = compare(results, data, arm, GUARD)
        return compare(results, data, arm, ref)

    def save_groups(parts, results, comparisons, arms):
        for arm, entry in comparisons.items():
            entry[GUARD] = relative[arm]
        with patch.object(scoring.base, "REFERENCES", (*scoring.base.REFERENCES, GUARD)):
            return save(parts, results, comparisons, arms)

    with patch.multiple(wide, OUT=OUT, ARCHIVE=ARCHIVE, HISTORY=HISTORY,
                        PRIMARY=PRIMARY, CONCAT=REFERENCE,
                        main_worker=main_worker, panel_worker=panel_worker), \
            patch.object(scoring, "compare", capture), \
            patch.object(scoring.base, "save_groups", save_groups), \
            patch.object(panel, "REFS", (*panel.REFS, GUARD)):
        wide.run(name, check_only)


def confirm_results(report, prior, arms, panels):
    scorer = wide.engine.main_score
    with patch.object(scorer, "CONTROLS", {arm: arm for arm in CONTROLS}):
        checked = scorer.audit(report["results"], prior)
    for label, verified in checked.items():
        report["control_audit"][label].update(verified)
    with patch.object(peer, "CONTROLS", CONTROLS):
        peer.confirm_results(report, prior, arms, panels)


def run(part="both", check_only=False):
    manifest = ARCHIVE / "MANIFEST.json"
    signature = sha(manifest)
    for name, suffix in (("main", ""), ("panel", "panel")):
        if part not in ("both", name):
            continue
        folder, prior = OUT / suffix, ARCHIVE / suffix
        current = folder / "issued.json"
        digest = sha(current)
        issue = read(current)
        check_controls(issue, read(prior / "issued.json"))
        replay(name, check_only)
        if sha(current) != digest or sha(manifest) != signature:
            raise ValueError("Predictor issue or control manifest changed during verification")
        if check_only:
            continue
        path = folder / "results.json"
        report = read(path)
        if report["issued"] != digest or report["primary"] != PRIMARY:
            raise ValueError("Unexpected issue or primary predictor in replay")
        panels = report["results"] if suffix else wide.engine.scoring.PANELS
        confirm_results(report, read(prior / "results.json"), issue["arms"], panels)
        report["provenance"][manifest.relative_to(ROOT).as_posix()] = signature
        report["predict_source"] = sha(Path(__file__))
        report["predict_reference"] = REFERENCE
        wide.engine.scoring.ns.write_json(path, report)
        print(name, "verified actions, scores, repairs and losses against", *CONTROLS, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("main", "panel", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.check_only)
