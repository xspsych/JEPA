"""Score failure-aware policies on the retained roster with the signed advantage scorer."""
import argparse
from pathlib import Path
from unittest.mock import patch

import advantage70_score as runner
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "failure70-v1"
BASE = runner.OUT
ARCHIVE = runner.ARCHIVE
HISTORY = (BASE / "repair", BASE / "feasible", BASE, *runner.HISTORY)
PRIMARY = "cf"
REFERENCE = runner.REFERENCE
CONTROLS = runner.CONTROLS


def main_worker(job):
    # Windows spawns a clean interpreter, so each worker must bind its own cache.
    recovery = runner.driver.wide.native.recovery
    with patch.object(recovery, "DEST", OUT):
        return recovery.worker(job)


def panel_worker(job):
    recovery = runner.driver.wide.native.recovery
    with patch.object(recovery, "DEST", OUT / "panel"):
        return recovery.worker(job)


def run(part="both", check_only=False):
    manifest = BASE / "MANIFEST.json"
    scorer = Path(runner.__file__).resolve()
    scorer_key = scorer.relative_to(ROOT).as_posix()
    refs = {manifest.relative_to(ROOT).as_posix(): sha(manifest), scorer_key: read(manifest)[scorer_key]}
    verify = runner.driver.wide.engine.main_score.verify
    verify(ROOT, refs)
    with patch.multiple(runner, OUT=OUT, HISTORY=HISTORY, PRIMARY=PRIMARY,
                        main_worker=main_worker, panel_worker=panel_worker):
        for name, suffix in (("main", ""), ("panel", "panel")):
            if part not in ("both", name):
                continue
            folder = OUT / suffix
            runner.run(name, check_only=check_only)
            verify(ROOT, refs)
            if check_only:
                continue
            path = folder / "results.json"
            report = read(path)
            if (report["primary"] != PRIMARY or report["issued"] != sha(folder / "issued.json")
                    or report["groups_csv"] != sha(folder / "groups.csv")
                    or report["advantage_source"] != refs[scorer_key]
                    or report["advantage_controls"] != list(CONTROLS)):
                raise ValueError("Failure replay or its retained controls changed")
            report["provenance"].update(refs)
            report["failure_source"] = sha(Path(__file__))
            report["failure_reference"] = REFERENCE
            report["failure_controls"] = list(CONTROLS)
            runner.driver.wide.engine.scoring.ns.write_json(path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=("main", "panel", "both"), default="both")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    run(args.part, args.check_only)
