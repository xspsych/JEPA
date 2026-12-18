"""Post-issue diagnostics only. Compare paired ordering without fitting or changing decisions."""
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
from encoder70_train import OUT, read, write, sha, refs, setup, load, resources, old, predictions, qd, diagnostics


def ordering(pred,actual):
    """Mean accuracy per informative window for 24 comparisons against its reference."""
    a = actual[:,1:]-actual[:,:1]
    b = pred[:,1:]-pred[:,:1]
    valid = np.abs(a)>1.e-8
    count = valid.sum(1)
    right = ((a*b>0).astype(float)+.5*(b==0))*valid
    good = count>0
    return dict(windows=int(good.sum()),pairs=int(count.sum()),
                accuracy=float((right.sum(1)[good]/count[good]).mean()) if good.any() else None)


def main():
    sig = read(OUT/"signatures.json")
    assert all(sha(OUT/f)==v for f,v in sig.items())
    lock = read(OUT/"locked.json")
    assert refs()==lock["refs"] and sha(OUT/"readouts.pkl")==lock["model"]
    device = setup()
    banks,pool = resources()
    d = old.load_train()["test"]
    pred,props = predictions(d,qd.env(),pool,banks,load(device),device)
    check = diagnostics(d,pred,props,lock["thresholds"])
    assert check==read(OUT/"holdout.json")["arms"]
    valid = d["present"]
    current = d["q"][...,0]
    future = old.targets(d)[valid]*current[valid,:,None]
    assert len(current)==183 and len(future)==60
    by_arm = {}
    for name,(now,tail) in pred.items():
        q = now[:,:,0]
        v = tail[valid].max(-1)
        truth = future.max(-1)
        def metrics(mask):
            sub = mask[valid]
            return dict(current=ordering(q[mask],current[mask]),joint=ordering(v[sub],truth[sub]),
                joint_mae=float(np.abs(tail[valid][sub]-future[sub]).mean()) if sub.any() else None)
        by_arm[name] = metrics(np.ones(len(current),bool))
        by_arm[name]["drives"] = {k:metrics(d["drive"]==k) for k in np.unique(d["drive"])}
        np.testing.assert_allclose(by_arm[name]["joint_mae"],check[name]["mae"])
        if name in ("baseline","dino_tree","wa_attention","attention","dino_wa","wa_dino"):
            print(name,by_arm[name]["current"],by_arm[name]["joint"],flush=True)
    write(OUT/"ranking.json",dict(source=sha(Path(__file__)),signature=sha(OUT/"signatures.json"),
                                 arms=by_arm,holdout_replay=True))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
