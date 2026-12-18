"""Native replay of wider predictors against the locked WA and concatenation controls."""
import argparse
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import concat70_score as engine
from peer_rank_paths import LAB, read, sha

OUT = LAB / "wide70-v1"
ARCHIVE = LAB / "concat70-v1"
PRIMARY = "dual48_h192"
CONCAT = "concat48"
HISTORY = (ARCHIVE, *engine.HISTORY)
native = engine.scoring.native


def main_worker(job):
    # Child processes on Windows import modules independently of parent patches.
    with patch.object(native.recovery, "DEST", OUT):
        return native.recovery.worker(job)


def panel_worker(job):
    with patch.object(native.recovery, "DEST", OUT / "panel"):
        return native.recovery.worker(job)


def track_repairs(repairs):
    """Read numeric_repair only from the cache entry the native lookup accepted."""
    lookup = engine.scoring.base._lookup

    def tracked(t, k, stage, digest, cache, stats):
        selected = None

        def loads(payload):
            nonlocal selected
            selected = pickle.loads(payload)
            return selected

        # The lookup may read stale entries before finding the selected trajectory.
        # Scope the adapter to the native module's row reader and keep validation intact.
        with patch.object(native, "pickle", SimpleNamespace(loads=loads)):
            row = lookup(t, k, stage, digest, cache, stats)
        if row is not None:
            if selected is None or selected["row"] is not row:
                raise ValueError(f"Cannot establish the origin of replay row {t}/{k}")
            if selected.get("numeric_repair"):
                repairs[t, k] = selected["numeric_repair"]
        return row

    return tracked


def complete_report(folder, repairs):
    out = folder / "results.json"
    report = read(out)
    issue = read(folder / "issued.json")
    if report["issued"] != sha(folder / "issued.json") or report["groups_csv"] != sha(folder / "groups.csv"):
        raise ValueError("Wide replay has changed since control validation")
    tokens = [t for t, row in issue["rows"].items() if row["panel"] == "hard"]
    for arm, result in report["results"]["all"].items():
        recorded = set(result.get("endpoint_repairs", ()))
        result["endpoint_repairs"] = [t for t in tokens if t in recorded or
                                      (t, result["actions"].get(t, 0)) in repairs]
    for arm in issue["arms"]:
        if not {engine.WA, CONCAT} <= report["comparisons"][arm].keys():
            raise ValueError(f"Missing matched comparison for {arm}")
    report["numeric_repairs"] = [{"token": t, "action": k, "repair": value}
                                 for (t, k), value in sorted(repairs.items())]
    report["wide_source"] = sha(Path(__file__))
    engine.scoring.ns.write_json(out, report)


def run(part="both", check_only=False):
    # The existing engine calls its second reference DINO. This study pairs the
    # same WA tree with the archived concat48 tree, including its original actions.
    with patch.multiple(engine, OUT=OUT, ARCHIVE=ARCHIVE, HISTORY=HISTORY,
                        PRIMARY=PRIMARY, DINO=CONCAT,
                        main_worker=main_worker, panel_worker=panel_worker):
        for name in ("main", "panel"):
            if part not in ("both", name):
                continue
            repairs = {}
            with patch.object(engine.scoring.base, "_lookup", track_repairs(repairs)):
                engine.run(name, check_only)
            if not check_only:
                complete_report(OUT / "panel" if name == "panel" else OUT, repairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("main", "panel", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.check_only)
