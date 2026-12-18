"""Replay concatenated encoder inputs against the two frozen single-encoder trees."""
import argparse
from pathlib import Path
from unittest.mock import patch

import query70_score as main_score
import query70_panel_score as panel_score
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "concat70-v1"
ARCHIVE = LAB / "encoder70-v1"
HISTORY = (ARCHIVE, ARCHIVE / "gate", LAB / "query70-b")
PRIMARY, WA, DINO = "concat48", "baseline", "dino_tree"
scoring = main_score.scoring


def main_worker(job):
    # Windows workers import fresh globals. Keep both caches local to this run.
    with patch.object(scoring.native.recovery, "DEST", OUT):
        return scoring.native.recovery.worker(job)


def panel_worker(job):
    with patch.object(scoring.native.recovery, "DEST", OUT / "panel"):
        return scoring.native.recovery.worker(job)


def controls(out, archive):
    manifest = read(ARCHIVE / "MANIFEST.json")
    refs = {}
    for name in ("issued.json", "results.json", "groups.csv"):
        key = (archive / name).relative_to(ROOT).as_posix()
        refs[key] = manifest[key]
    main_score.verify(ROOT, refs)
    prior = read(archive / "results.json")
    if prior["issued"] != sha(archive / "issued.json") or prior["groups_csv"] != sha(archive / "groups.csv"):
        raise ValueError("Encoder scores do not match their signed issue and groups")
    previous, issue = read(archive / "issued.json"), read(out / "issued.json")
    if not {PRIMARY, WA, DINO} <= set(issue["arms"]) or list(issue["rows"]) != list(previous["rows"]):
        raise ValueError("Missing concatenation control or changed encoder roster")
    for token, row in issue["rows"].items():
        for arm in (WA, DINO):
            if row["choices"][arm]["action"] != previous["rows"][token]["choices"][arm]["action"]:
                raise ValueError(f"Changed {arm} action at {token}")
    return prior, refs


def score_main(check_only):
    # Collect the DINO comparison while all per-window native rows are available.
    compare, save = scoring.compare, scoring.base.save_groups
    relative = {}

    def capture(results, data, arm, ref):
        if ref == "A":
            relative[arm] = compare(results, data, arm, DINO)
        return compare(results, data, arm, ref)

    def groups(parts, results, comparisons, arms):
        for name, entry in comparisons.items():
            entry[DINO] = relative[name]
        with patch.object(scoring.base, "REFERENCES", (*scoring.base.REFERENCES, DINO)):
            return save(parts, results, comparisons, arms)

    with patch.object(main_score, "OUT", OUT), patch.object(main_score, "batch", main_worker), \
            patch.object(main_score, "HISTORY", (*HISTORY, *main_score.HISTORY)), \
            patch.object(scoring, "compare", capture), patch.object(scoring.base, "save_groups", groups):
        main_score.main(check_only)


def score_panel(check_only):
    lookup = scoring.hard_row

    def cached(*args):
        # Query70 records endpoint repairs from its own output and its original panel.
        # Leave repaired rows from other archives to the local worker for full provenance.
        t, k = args[:2]
        other = [path / "panel" for path in HISTORY
                 if not (path / "panel/native" / str(k) / "endpoint-repairs" / (t + ".json")).is_file()]
        with patch.object(scoring, "HISTORY", (*scoring.HISTORY, *other)):
            return lookup(*args)

    with patch.object(panel_score, "OUT", OUT / "panel"), patch.object(panel_score, "batch", panel_worker), \
            patch.object(panel_score, "REFS", (*panel_score.REFS, DINO)), patch.object(scoring, "hard_row", cached):
        panel_score.main(check_only)


def run(part="both", check_only=False):
    # The query scorer uses an old experiment name for its final status line.
    def status(*args, **kwargs):
        if args and args[0] == "Attention minus baseline":
            args = (PRIMARY, "minus", WA, *args[1:])
        print(*args, **kwargs)

    for name, module, evaluate in (("main", main_score, score_main), ("panel", panel_score, score_panel)):
        if part not in ("both", name):
            continue
        subdir = "panel" if name == "panel" else ""
        out = OUT / subdir
        prior, refs = controls(out, ARCHIVE / subdir)
        with patch.object(main_score, "PRIMARY", PRIMARY), patch.object(module, "print", status, create=True):
            evaluate(check_only)
        if check_only:
            continue
        report = read(out / "results.json")
        if report["issued"] != sha(out / "issued.json") or report["groups_csv"] != sha(out / "groups.csv"):
            raise ValueError("Concat scores do not match their signed issue and groups")
        main_score.verify(ROOT, refs)
        with patch.object(main_score, "CONTROLS", {WA: WA, DINO: DINO}):
            audit = main_score.audit(report["results"], prior)
        for label, values in audit.items():
            report["control_audit"][label].update(values)
        report["provenance"].update(refs)
        report["concat_source"] = sha(Path(__file__))
        report["primary"] = PRIMARY
        scoring.ns.write_json(out / "results.json", report)
        for ref in (WA, DINO):
            pair = report["comparisons"][PRIMARY][ref]
            print(name, PRIMARY, "minus", ref, pair["delta"], "Hard losses", len(pair["lost"]["all"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("main", "panel", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.check_only)
