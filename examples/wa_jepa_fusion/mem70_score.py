"""Native paired replay of six memory ablations against sealed Failure70 cf."""
import argparse
from pathlib import Path
from unittest.mock import patch

import roadmargin_score as adapter
from peer_rank_paths import LAB, ROOT, read, sha

OUT = LAB / "mem70-v1"
ROADFIX = LAB / "roadfix-v1"
PRIMARY = "B8_memory"
REFERENCE = "cf"
ARMS = tuple(f"{view}_{mode}" for mode in ("static", "memory", "history")
             for view in ("B8", "C8"))


def main_worker(job):
    # Fresh Windows workers must bind the output directory themselves.
    recovery = adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT):
        return recovery.worker(job)


def panel_worker(job):
    recovery = adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT / "panel"):
        return recovery.worker(job)


def issued_cache(suffix):
    """Only direct policy caches are eligible. Never traverse diagnostic subtrees."""
    signature = ROADFIX / "signatures.json"
    signed = read(signature)
    prior = ROADFIX / suffix / "issued.json"
    if sha(prior) != signed[prior.relative_to(ROADFIX).as_posix()]:
        raise ValueError("Changed Roadfix policy issue")
    files = [signature, prior]
    roots = (ROADFIX,) if suffix else (ROADFIX, ROADFIX / "fixed")
    for root in roots:
        folder = root / suffix
        policy = folder / "issued.json"
        issue = read(policy)
        if root != ROADFIX:
            # The sensitivity actions were saved with the original predictions.
            refs = issue["refs"]
            if (refs["../issued.json"] != signed["issued.json"]
                    or refs["../predicted.npz"] != signed["predicted.npz"]
                    or refs["../signatures.json"] != sha(signature)
                    or read(folder / "results.json")["issued"] != sha(policy)):
                raise ValueError("Unbound Roadfix sensitivity issue")
            files.extend((policy, folder / "results.json"))
        for pattern, hard in (("native/*/rows/*.pkl", True), ("regular/*/*.pkl", False)):
            for path in sorted(folder.glob(pattern)):
                row = issue["rows"][path.stem]
                action = int(path.parent.parent.name if hard else path.parent.name)
                if ((row["panel"] == "hard") != hard or path.resolve() != path
                        or action not in {v["action"] for v in row["choices"].values()}):
                    raise ValueError(f"Unissued cache row at {path}")
                files.append(path)
    return roots, {path.relative_to(ROOT).as_posix(): sha(path) for path in files}


def run(part="both", check_only=False):
    scorer = Path(adapter.__file__).resolve()
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in (scorer, Path(__file__).resolve())}
    for name, suffix in (("main", ""), ("panel", "panel")):
        if part not in ("both", name):
            continue
        folder = OUT / suffix
        roots, refs = issued_cache(suffix)
        refs.update(sources)
        with patch.multiple(adapter, OUT=OUT, PRIMARY=PRIMARY, REFERENCE=REFERENCE, ARMS=ARMS,
                            HISTORY=(*roots, *adapter.HISTORY),
                            main_worker=main_worker, panel_worker=panel_worker):
            adapter.run(name, check_only)
        adapter.engine.main_score.verify(ROOT, refs)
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
            raise ValueError(f"Inconsistent Mem70 replay on {name}")
        report["provenance"].update(refs)
        report["mem70_source"] = sha(Path(__file__))
        report["mem70_reference"] = REFERENCE
        report["mem70_arms"] = list(ARMS)
        adapter.scoring.ns.write_json(path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=("main", "panel", "both"), default="both")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    run(args.part, args.check_only)
