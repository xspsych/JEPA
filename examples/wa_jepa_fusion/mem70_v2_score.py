"""Run the frozen six-arm Mem70 replay or independently verify signed v2 decisions."""
import argparse
from pathlib import Path
from unittest.mock import patch

from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "mem70-v2"


def main_worker(job):
    # Windows starts a new interpreter. Bind the v2 cache inside each worker.
    from mem70_score import adapter
    recovery = adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT):
        return recovery.worker(job)


def panel_worker(job):
    from mem70_score import adapter
    recovery = adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT / "panel"):
        return recovery.worker(job)


def verify():
    # The independent CPU verifier imports system NumPy. Keep it out of every
    # native scoring process, including workers re-importing this module.
    import mem70_verify_actions as verifier
    with patch.multiple(verifier, OUT=OUT, REFS={}):
        verifier.main()


def run(part="both", check_only=False):
    import mem70_score as scorer
    script = Path(__file__).resolve()
    previous = Path(scorer.__file__).resolve()
    refs = {p.relative_to(ROOT).as_posix(): sha(p) for p in (script, previous)}
    with patch.multiple(scorer, OUT=OUT, main_worker=main_worker, panel_worker=panel_worker):
        for name, suffix in (("main", ""), ("panel", "panel")):
            if part not in ("both", name):
                continue
            folder = OUT / suffix
            scorer.run(name, check_only)
            scorer.adapter.engine.main_score.verify(ROOT, refs)
            if check_only:
                continue
            path = folder / "results.json"
            report = read(path)
            if (report["primary"] != "B8_memory" or report["mem70_reference"] != "cf"
                    or report["mem70_arms"] != list(scorer.ARMS)
                    or report["mem70_source"] != refs[previous.relative_to(ROOT).as_posix()]
                    or report["issued"] != sha(folder / "issued.json")
                    or report["groups_csv"] != sha(folder / "groups.csv")):
                raise ValueError(f"Unexpected Mem70 v2 replay for {name}")
            report["provenance"].update(refs)
            report["mem70_v2_source"] = refs[script.relative_to(ROOT).as_posix()]
            scorer.adapter.scoring.ns.write_json(path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=("main", "panel", "both"), default="both")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Native preflight without scoring")
    modes.add_argument("--verify", action="store_true", help="Verify both decision panels without native scoring")
    args = cli.parse_args()
    if args.verify:
        if args.part != "both":
            cli.error("Independent verification covers both signed panels")
        verify()
    else:
        run(args.part, args.check_only)
