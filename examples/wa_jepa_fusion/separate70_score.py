"""Replay the sealed motion/static split with four controls from the width study."""
import argparse
from pathlib import Path
from unittest.mock import patch

import wide70_score as wide
from peer_rank_paths import LAB, read, sha

OUT = LAB / "separate70-v1"
ARCHIVE = wide.OUT
HISTORY = (ARCHIVE, *wide.HISTORY)
PRIMARY = "split"
SECOND = "dual48_h192"
CONTROLS = ("baseline", SECOND, "single48_h192", "dual48_h192_mean")


def main_worker(job):
    # Windows workers import the module afresh. Bind the output inside each child.
    with patch.object(wide.native.recovery, "DEST", OUT):
        return wide.native.recovery.worker(job)


def panel_worker(job):
    with patch.object(wide.native.recovery, "DEST", OUT / "panel"):
        return wide.native.recovery.worker(job)


def check_controls(issue, previous):
    if not {PRIMARY, *CONTROLS} <= set(issue["arms"]):
        raise ValueError("Missing split or frozen control")
    if list(issue["rows"]) != list(previous["rows"]):
        raise ValueError("Changed evaluation window order")
    for token, row in issue["rows"].items():
        old = previous["rows"][token]
        for arm in CONTROLS:
            if row["choices"][arm]["action"] != old["choices"][arm]["action"]:
                raise ValueError(f"Changed frozen action for {token}/{arm}")


def confirm_results(report, prior):
    scorer = wide.engine.main_score
    with patch.object(scorer, "CONTROLS", {arm: arm for arm in CONTROLS}):
        checked = scorer.audit(report["results"], prior)
    for label, verification in checked.items():
        report["control_audit"][label].update(verification)
    for arm in CONTROLS:
        new = report["results"]["all"][arm]
        old = prior["results"]["all"][arm]
        if set(new["endpoint_repairs"]) != set(old["endpoint_repairs"]):
            raise ValueError(f"Endpoint repair set changed for {arm}")


def run(part="both", check_only=False):
    # Wide70 handles per-cache numeric repair tracking, including hits from old runs.
    with patch.multiple(wide, OUT=OUT, ARCHIVE=ARCHIVE, HISTORY=HISTORY,
                        PRIMARY=PRIMARY, CONCAT=SECOND,
                        main_worker=main_worker, panel_worker=panel_worker):
        for name, suffix in (("main", ""), ("panel", "panel")):
            if part not in ("both", name):
                continue
            folder, prior = OUT / suffix, ARCHIVE / suffix
            current = folder / "issued.json"
            digest = sha(current)
            check_controls(read(current), read(prior / "issued.json"))
            wide.run(name, check_only)
            if sha(current) != digest:
                raise ValueError("Motion/static issue changed during verification")
            if check_only:
                continue
            path = folder / "results.json"
            report = read(path)
            if report["issued"] != digest or report["primary"] != PRIMARY:
                raise ValueError("Unexpected issue or primary policy in split results")
            confirm_results(report, read(prior / "results.json"))
            report["separate_source"] = sha(Path(__file__))
            wide.engine.scoring.ns.write_json(path, report)
            print(name, "verified archived scores, actions and repairs for", *CONTROLS, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("main", "panel", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.check_only)
