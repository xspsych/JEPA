"""Score the already sealed crossover in the pinned native scoring runtime."""
from pathlib import Path
from unittest.mock import patch

from mem70_threshold import OUT, VERSIONS, ARMS, PRIMARY, read, sha
from peer_rank_paths import ROOT
import mem70_score as scorer

earlier_cache = scorer.issued_cache


def main_worker(job):
    recovery = scorer.adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT):
        return recovery.worker(job)


def panel_worker(job):
    recovery = scorer.adapter.scoring.native.recovery
    with patch.object(recovery, "DEST", OUT/"panel"):
        return recovery.worker(job)


def issued_cache(suffix):
    roots, refs = earlier_cache(suffix)
    files = [Path(__file__).resolve(), OUT/"signatures.json"]
    for parent in VERSIONS.values():
        folder = parent/suffix
        policy = folder/"issued.json"
        signature = parent/"signatures.json"
        assert sha(policy) == read(signature)[policy.relative_to(parent).as_posix()]
        records = read(policy)["rows"]
        files.extend((policy, signature))
        for pattern, hard in (("native/*/rows/*.pkl", True), ("regular/*/*.pkl", False)):
            for path in sorted(folder.glob(pattern)):
                row = records[path.stem]
                k = int(path.parent.parent.name if hard else path.parent.name)
                assert path.resolve() == path and (row["panel"] == "hard") == hard
                assert k in {v["action"] for v in row["choices"].values()}
                files.append(path)
    refs.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return (*VERSIONS.values(), *roots), refs


def main():
    signed = read(OUT/"signatures.json")
    assert set(signed) == {"issued.json", "panel/issued.json"}
    assert all(sha(OUT/key) == digest for key, digest in signed.items())
    with patch.multiple(scorer, OUT=OUT, PRIMARY=PRIMARY, ARMS=ARMS, issued_cache=issued_cache,
                        main_worker=main_worker, panel_worker=panel_worker):
        scorer.run()
    assert all(sha(OUT/key) == digest for key, digest in signed.items())
    for suffix in ("", "panel"):
        folder = OUT/suffix
        path = folder/"results.json"
        result = read(path)
        assert result["primary"] == PRIMARY and result["mem70_arms"] == list(ARMS)
        assert result["issued"] == sha(folder/"issued.json")
        assert result["groups_csv"] == sha(folder/"groups.csv")
        result["threshold_source"] = sha(Path(__file__))
        scorer.adapter.scoring.ns.write_json(path, result)


if __name__ == "__main__":
    main()
