"""Apply the original experimental pipeline to the separately sealed association experiment."""
import sys
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import mem70_train as train
import mem70_issue as issue
import mem70_eval as evaluate
import mem70_cache as cache
from mem70_train import torch,np,mw
from pathlib import Path

OUT=cache.LAB/"mem70-v2"


def main():
    torch.set_num_threads(2)
    with patch.object(train,"OUT",OUT),patch.object(issue,"OUT",OUT),patch.object(evaluate,"OUT",OUT), \
         patch.object(mw,"DIAGNOSTIC",()),threadpool_limits(limits=1,user_api="blas"):
        if sys.argv[1]=="train":
            train.run()
        elif sys.argv[1]=="issue":
            issue.run()
        elif sys.argv[1]=="eval":
            with patch.object(evaluate,"PAIRS",[(v+"_"+a,v+"_"+b) for a,b in
                    [("static","memory"),("memory","history")] for v in mw.VIEWS]):
                evaluate.run()
            with np.load(cache.OUT/"test.npz") as v1,np.load(OUT/"test.npz") as v2:
                for k in ("token","B8_static","C8_static"):
                    np.testing.assert_array_equal(v1[k],v2[k])
            print("Both static controls reproduced exactly.")
        else:
            raise ValueError("Choose train, issue or eval")


if __name__=="__main__":
    main()
