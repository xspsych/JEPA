"""Native paired replay of nine Roadfix policies against the sealed Failure70 cf."""
import argparse
from pathlib import Path
from unittest.mock import patch

import roadmargin_score as adapter
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "roadfix-v1"
PRIMARY = "B8_both"
REFERENCE = "cf"
ARMS = tuple(f"{view}_{mode}" for mode in ("risk", "value", "both")
             for view in ("B8", "C8", "A8"))


def main_worker(job):
    # Spawned Windows workers import unpatched modules. Bind their own cache.
    recovery = adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT):
        return recovery.worker(job)


def panel_worker(job):
    recovery = adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT / "panel"):
        return recovery.worker(job)


def run(part="both", check_only=False):
    # Only the scoring code is shared. Its BASE and HISTORY are Failure70
    # and earlier native caches, independent of the road-margin diagnostics.
    scorer = Path(adapter.__file__).resolve()
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in (scorer, Path(__file__).resolve())}
    with patch.multiple(adapter, OUT=OUT, PRIMARY=PRIMARY, REFERENCE=REFERENCE, ARMS=ARMS,
                        main_worker=main_worker, panel_worker=panel_worker):
        for name, suffix in (("main", ""), ("panel", "panel")):
            if part not in ("both", name):
                continue
            folder = OUT / suffix
            adapter.run(name, check_only)
            adapter.engine.main_score.verify(ROOT, sources)
            if check_only:
                continue
            path = folder / "results.json"
            report = read(path)
            if (report["primary"] != PRIMARY or report["issued"] != sha(folder / "issued.json")
                    or report["groups_csv"] != sha(folder / "groups.csv")
                    or report["roadmargin_source"] != sources[scorer.relative_to(ROOT).as_posix()]
                    or report["roadmargin_reference"] != REFERENCE
                    or report["roadmargin_arms"] != list(ARMS)
                    or any(REFERENCE not in report["comparisons"][arm] for arm in ARMS)):
                raise ValueError(f"Inconsistent Roadfix replay on {name}")
            report["provenance"].update(sources)
            report["roadfix_source"] = sha(Path(__file__))
            report["roadfix_reference"] = REFERENCE
            report["roadfix_arms"] = list(ARMS)
            adapter.scoring.ns.write_json(path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=("main", "panel", "both"), default="both")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    run(args.part, args.check_only)
