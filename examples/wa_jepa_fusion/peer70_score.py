"""Replay motion policies against the frozen WA tree and no-actors guard."""
import argparse
from pathlib import Path
from unittest.mock import patch

import wide70_score as wide
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "peer70-v1"
ARCHIVE = LAB / "separate70-v1" / "guard"
HISTORY = (ARCHIVE, ARCHIVE.parent, wide.OUT, *wide.HISTORY)
PRIMARY = "motion"
SECOND = "no_actors_guard"
CONTROLS = (wide.engine.WA, SECOND)


def main_worker(job):
    # Windows spawns fresh interpreters, so bind the cache path in each worker.
    with patch.object(wide.native.recovery, "DEST", OUT):
        return wide.native.recovery.worker(job)


def panel_worker(job):
    with patch.object(wide.native.recovery, "DEST", OUT / "panel"):
        return wide.native.recovery.worker(job)


def confirm_results(report, prior, arms, panels):
    # The engine already checks scores, actions and per-group data before Wide70
    # reconciles endpoint repairs from all accepted historical cache entries.
    for arm in CONTROLS:
        current = report["results"]["all"][arm]
        old = prior["results"]["all"][arm]
        if set(current["endpoint_repairs"]) != set(old["endpoint_repairs"]):
            raise ValueError(f"Endpoint repairs changed for {arm}")
        for label, scores in prior["results"].items():
            if report["control_audit"][label][arm] != scores[arm]["score"]:
                raise ValueError(f"Missing archived control score for {label}/{arm}")
    for arm in arms:
        for ref in CONTROLS:
            pair = report["comparisons"][arm][ref]
            losses = pair["lost_by_panel"]
            if set(losses) != set(panels) or losses["all"] != pair["lost_by_metric"]:
                raise ValueError(f"Inconsistent loss panels for {arm}/{ref}")
            for label, metrics in losses.items():
                tokens = sorted({t for items in metrics.values() for t in items})
                if set(metrics) != set(wide.native.panel.HARD_KEYS) or tokens != pair["lost"][label]:
                    raise ValueError(f"Invalid per-window losses for {label}/{arm}/{ref}")


def run(part="both", check_only=False):
    controls = wide.engine.controls

    def guard_controls(out, archive):
        # Guard files are signed by the parent study's manifest. Keep the actual
        # guard subdirectory for both the frozen issue and the score audit.
        manifest = ARCHIVE.parent / "MANIFEST.json"
        digest = sha(manifest)
        with patch.object(wide.engine, "ARCHIVE", ARCHIVE.parent):
            prior, refs = controls(out, archive)
        refs[manifest.relative_to(ROOT).as_posix()] = digest
        return prior, refs

    with patch.multiple(wide, OUT=OUT, ARCHIVE=ARCHIVE, HISTORY=HISTORY,
                        PRIMARY=PRIMARY, CONCAT=SECOND,
                        main_worker=main_worker, panel_worker=panel_worker), \
            patch.object(wide.engine, "controls", guard_controls):
        for name, suffix in (("main", ""), ("panel", "panel")):
            if part not in ("both", name):
                continue
            folder = OUT / suffix
            current = folder / "issued.json"
            digest = sha(current)
            wide.run(name, check_only)
            if sha(current) != digest:
                raise ValueError("Motion issue changed during verification")
            if check_only:
                continue
            path = folder / "results.json"
            report = read(path)
            if report["issued"] != digest or report["primary"] != PRIMARY:
                raise ValueError("Unexpected issue or primary policy in motion results")
            panels = report["results"] if suffix else wide.engine.scoring.PANELS
            confirm_results(report, read(ARCHIVE / suffix / "results.json"), read(current)["arms"], panels)
            report["peer_source"] = sha(Path(__file__))
            wide.engine.scoring.ns.write_json(path, report)
            print(name, "verified actions, scores, repairs and comparisons against", *CONTROLS, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("main", "panel", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.check_only)
