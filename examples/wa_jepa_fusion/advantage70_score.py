"""Native replay of relative-return policies against three frozen retained policies."""
import argparse
from math import isclose
from pathlib import Path
from unittest.mock import patch

import predict70_score as driver
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "advantage70-v1"
ARCHIVE = driver.OUT / "retained"
HISTORY = (ARCHIVE, driver.OUT, *driver.HISTORY)
PRIMARY = "joint"
REFERENCE = "history"
SECOND = "fpd_1718"
CONTROLS = (driver.wide.engine.WA, REFERENCE, SECOND)


def main_worker(job):
    # Spawned interpreters get their own module globals on Windows.
    with patch.object(driver.wide.native.recovery, "DEST", OUT):
        return driver.wide.native.recovery.worker(job)


def panel_worker(job):
    with patch.object(driver.wide.native.recovery, "DEST", OUT / "panel"):
        return driver.wide.native.recovery.worker(job)


def verify_pairs(report, prior, arms, panels):
    with patch.object(driver, "CONTROLS", CONTROLS):
        driver.confirm_results(report, prior, arms, panels)
    for arm in arms:
        for ref in CONTROLS:
            pair = report["comparisons"][arm][ref]
            for panel in ("regular", "shard"):
                if panel in report["results"]:
                    values = report["results"][panel]
                    delta = values[arm]["score"] - values[ref]["score"]
                    if not isclose(pair["ordinary_delta"][panel], delta, rel_tol=0, abs_tol=1.e-9):
                        raise ValueError(f"Ordinary score mismatch on {panel}/{arm}/{ref}")


def run(part="both", check_only=False):
    engine = driver.wide.engine
    controls = engine.controls
    manifest = ARCHIVE.parent / "MANIFEST.json"
    signature = sha(manifest)
    manifest_key = manifest.relative_to(ROOT).as_posix()
    scorer = Path(driver.__file__).resolve()
    driver_key = scorer.relative_to(ROOT).as_posix()
    driver_digest = read(manifest)[driver_key]
    if sha(scorer) != driver_digest:
        raise ValueError("The retained scoring adapter has changed")

    def retained_controls(out, archive):
        # Both panels are signed under predict70-v1 rather than under retained/.
        with patch.object(engine, "ARCHIVE", ARCHIVE.parent):
            prior, refs = controls(out, archive)
        refs.update({manifest_key: signature, driver_key: driver_digest})
        return prior, refs

    with patch.multiple(driver, OUT=OUT, ARCHIVE=ARCHIVE, HISTORY=HISTORY,
                        PRIMARY=PRIMARY, REFERENCE=REFERENCE, GUARD=SECOND,
                        CONTROLS=CONTROLS, main_worker=main_worker, panel_worker=panel_worker), \
            patch.object(engine, "controls", retained_controls):
        for name, suffix in (("main", ""), ("panel", "panel")):
            if part not in ("both", name):
                continue
            folder, prior = OUT / suffix, ARCHIVE / suffix
            current = folder / "issued.json"
            digest = sha(current)
            issue = read(current)
            driver.check_controls(issue, read(prior / "issued.json"))
            driver.replay(name, check_only)
            if sha(current) != digest or sha(manifest) != signature:
                raise ValueError("Advantage issue or retained manifest changed during verification")
            if check_only:
                continue
            path = folder / "results.json"
            report = read(path)
            if report["issued"] != digest or report["primary"] != PRIMARY:
                raise ValueError("Unexpected issue or primary policy in advantage replay")
            panels = report["results"] if suffix else engine.scoring.PANELS
            verify_pairs(report, read(prior / "results.json"), issue["arms"], panels)
            report["advantage_source"] = sha(Path(__file__))
            report["advantage_reference"] = REFERENCE
            report["advantage_controls"] = list(CONTROLS)
            engine.scoring.ns.write_json(path, report)
            print(name, "verified actions, scores, repairs and losses against", *CONTROLS, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("main", "panel", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.check_only)
