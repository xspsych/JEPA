"""Score the signed fixed-threshold sensitivity in the isolated NAVSIM environment."""
from unittest.mock import patch
import roadfix_score as scorer
from peer_rank_paths import read,sha

ROOT=scorer.OUT
DEST=ROOT/"fixed"


def worker(job):
    with patch.object(scorer.adapter.scoring.native.recovery,"DEST",DEST):
        return scorer.adapter.scoring.native.recovery.worker(job)


def main():
    # Load the pinned evaluation bundle before importing any numerical library.
    scorer.adapter.scoring.native.initialize()
    np=scorer.adapter.scoring.ns.nav.np
    refs=read(ROOT/"signatures.json")
    assert all(sha(ROOT/k)==h for k,h in refs.items())
    for tag in ("","panel"):
        issue=read((DEST if not tag else ROOT/tag)/"issued.json")
        with np.load(ROOT/tag/"predicted.npz") as z:
            assert list(issue["rows"])==list(z["token"])
            for k in scorer.ARMS:
                np.testing.assert_array_equal([row["choices"][k]["action"] for row in issue["rows"].values()],
                                              z[k+"_old"])
    with patch.multiple(scorer,OUT=DEST,main_worker=worker), \
         patch.object(scorer.adapter,"HISTORY",(ROOT,*scorer.adapter.HISTORY)):
        scorer.run("main")


if __name__=="__main__":
    main()
