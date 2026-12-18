"""Sensitivity only. Replay the already saved old-threshold actions on the first 22 groups."""
from pathlib import Path
from unittest.mock import patch
import os
import numpy as np
import roadfix_score as scorer
from roadfix_train import read,save,sha,OUT,OLD_CUT

DEST=OUT/"fixed"


def worker(job):
    with patch.object(scorer.adapter.scoring.native.recovery,"DEST",DEST):
        return scorer.adapter.scoring.native.recovery.worker(job)


def main():
    signed=read(OUT/"signatures.json")
    assert all(sha(OUT/k)==h for k,h in signed.items())
    DEST.mkdir(exist_ok=True)
    for tag in ("panel",""):
        src=OUT/tag/"issued.json"
        pred=OUT/tag/"predicted.npz"
        d=read(src)
        with np.load(pred) as z:
            np.testing.assert_array_equal(z["token"],list(d["rows"]))
            for key in scorer.ARMS:
                a=z[key+"_old"]
                change=int((a!=z["cf"]).sum())
                assert change==d["gate"][key]["old_threshold_changes"]
                d["gate"][key].update(changed=change,threshold=OLD_CUT)
                for row,k in zip(d["rows"].values(),a,strict=True):
                    if tag:
                        assert row["choices"][key]["action"]==k
                    row["choices"][key]["action"]=int(k)
        if not tag:
            files=[OUT/k for k in d["refs"]]+[OUT/"signatures.json",src,Path(__file__)]
            d["refs"]={Path(os.path.relpath(f.resolve(),DEST)).as_posix():sha(f) for f in files}
            d["sensitivity"]="Already signed *_old decisions, unchanged extra 12 groups"
            if (DEST/"issued.json").exists():
                assert read(DEST/"issued.json")==d
            else:
                save(DEST/"issued.json",d)
    with patch.multiple(scorer,OUT=DEST,main_worker=worker), \
         patch.object(scorer.adapter,"HISTORY",(OUT,*scorer.adapter.HISTORY)):
        scorer.run("main")


if __name__=="__main__":
    main()
