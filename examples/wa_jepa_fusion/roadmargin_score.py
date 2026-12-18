"""Replay eight road-margin policies against the sealed Failure70 cf actions."""
import argparse
from pathlib import Path
from unittest.mock import patch

import failure70_score as replay
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "roadmargin-v1"
BASE = replay.OUT
HISTORY = (BASE, *replay.HISTORY)
PRIMARY = "B8_adaptive"
REFERENCE = "cf"
ARMS = tuple(f"{view}_{margin}" for view in ("B8", "C8")
             for margin in ("20", "30", "50", "adaptive"))
engine = replay.runner.driver.wide.engine
scoring = engine.scoring


def main_worker(job):
    # Windows spawns a clean process. Route native misses to this run only.
    with patch.object(scoring.native.recovery, "DEST", OUT):
        return scoring.native.recovery.worker(job)


def panel_worker(job):
    with patch.object(scoring.native.recovery, "DEST", OUT / "panel"):
        return scoring.native.recovery.worker(job)


def check_issue(folder, prior):
    manifest = BASE / "MANIFEST.json"
    signed = read(manifest)
    files = [Path(replay.__file__).resolve(), *(prior/name for name in
             ("issued.json", "results.json", "groups.csv"))]
    keys = [f.relative_to(ROOT).as_posix() for f in files]
    refs = {key: signed[key] for key in keys}
    refs[manifest.relative_to(ROOT).as_posix()] = sha(manifest)
    current = folder / "issued.json"
    refs[current.relative_to(ROOT).as_posix()] = sha(current)
    engine.main_score.verify(ROOT, refs)
    previous, issue = read(prior/"issued.json"), read(current)
    retained = previous["arms"]
    if (REFERENCE not in retained or set(issue["arms"]) != set(retained).union(ARMS)
            or list(issue["rows"]) != list(previous["rows"])):
        raise ValueError("Changed Failure70 roster or unexpected road-margin policies")
    for token, row in issue["rows"].items():
        old = previous["rows"][token]
        for arm in retained:
            if row["choices"][arm]["action"] != old["choices"][arm]["action"]:
                raise ValueError(f"Changed archived action at {token}/{arm}")
    return refs, retained, issue["arms"]


def score(name, check_only):
    # Capture cf while the native evaluator still holds each ordinary and Hard
    # row. Adding it to distill70_score.REFERENCES would demand a V5 cf policy.
    compare, save = scoring.compare, scoring.base.save_groups
    relative = {}

    def capture(results, data, arm, ref):
        if ref == "A":
            relative[arm] = compare(results, data, arm, REFERENCE)
        return compare(results, data, arm, ref)

    def groups(parts, results, comparisons, arms):
        for arm, entry in comparisons.items():
            entry[REFERENCE] = relative[arm]
        with patch.object(scoring.base, "REFERENCES", (*scoring.base.REFERENCES, REFERENCE)):
            return save(parts, results, comparisons, arms)

    with patch.multiple(replay, OUT=OUT, HISTORY=HISTORY, PRIMARY=PRIMARY,
                        main_worker=main_worker, panel_worker=panel_worker), \
            patch.object(scoring, "compare", capture), \
            patch.object(scoring.base, "save_groups", groups), \
            patch.object(engine.panel_score, "REFS", (*engine.panel_score.REFS, REFERENCE)):
        replay.run(name, check_only)


def run(part="both", check_only=False):
    for name, suffix in (("main", ""), ("panel", "panel")):
        if part not in ("both", name):
            continue
        folder, prior = OUT / suffix, BASE / suffix
        refs, retained, arms = check_issue(folder, prior)
        score(name, check_only)
        engine.main_score.verify(ROOT, refs)
        if check_only:
            continue
        path = folder / "results.json"
        report, old = read(path), read(prior / "results.json")
        if (report["primary"] != PRIMARY or report["issued"] != sha(folder / "issued.json")
                or report["groups_csv"] != sha(folder / "groups.csv")
                or report["failure_source"] != sha(Path(replay.__file__))):
            raise ValueError("Road-margin report does not match the signed replay")
        # Reproduce every archived policy and audit all cf pairwise losses.
        with patch.object(engine.main_score, "CONTROLS", {k: k for k in retained}):
            verified = engine.main_score.audit(report["results"], old)
        for label, values in verified.items():
            report["control_audit"][label].update(values)
        panels = report["results"] if suffix else scoring.PANELS
        with patch.object(replay.runner, "CONTROLS", (REFERENCE,)):
            replay.runner.verify_pairs(report, old, arms, panels)
        report["provenance"].update(refs)
        report["roadmargin_source"] = sha(Path(__file__))
        report["roadmargin_reference"] = REFERENCE
        report["roadmargin_arms"] = list(ARMS)
        scoring.ns.write_json(path, report)
        pair = report["comparisons"][PRIMARY][REFERENCE]
        print(name, PRIMARY, "minus", REFERENCE, pair["delta"],
              "Hard losses", len(pair["lost"]["all"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=("main", "panel", "both"), default="both")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    run(args.part, args.check_only)
