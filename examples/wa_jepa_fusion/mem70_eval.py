"""Post-issue evaluation of the structural memory, including same-drive history placebos."""
from pathlib import Path
import csv
import numpy as np
from mem70_train import (mw,OUT,BASE,sha,save,read,verify,build_targets,get_rows,cohort,previous,
                         plan,evaluate,digest)
from suff70_data import labels

PAIRS=[("state","current"),("B8_static","B8_links"),("B8_static","B8_filter"),
       ("B8_links","B8_memory"),("B8_filter","B8_memory")]
for v in mw.VIEWS:
    for left,right in (("state","memory"),("current","bare"),("bare","static"),
                       ("static","memory"),("memory","history"),("shuffle","history")):
        PAIRS.append((left if left in ("state","current") else v+"_"+left,v+"_"+right))


def loss(p,truth,mask):
    result=[]
    for j,q in enumerate(np.split(p[...,:mw.WIDTH],np.cumsum(mw.SIZES)[:-1],axis=-1)):
        assert q.min()>=0 and q.max()<=1.
        np.testing.assert_allclose(q.sum(-1),1.,atol=2.e-6)
        y=np.eye(q.shape[-1])[truth[...,j]]
        nll=-np.log((y*q).sum(-1).clip(1.e-12,1.))
        brier=((y-q)**2).sum(-1)
        keep=mask[...,j]
        assert keep.any(1).all()
        result.append(np.stack([(keep*v).sum(1)/keep.sum(1) for v in (nll,brier)],1))
    return np.stack(result,1)


def score(metrics,drive):
    windows=metrics.mean(0)
    d={str(g):metrics[drive==g].mean(0) for g in np.unique(drive)}
    groups=np.stack(list(d.values())).mean(0)
    return dict(nll=groups[:,0].tolist(),brier=groups[:,1].tolist(),
                window_nll=windows[:,0].tolist(),window_brier=windows[:,1].tolist(),
                per_drive={g:dict(nll=v[:,0].tolist(),brier=v[:,1].tolist()) for g,v in d.items()})


def evaluate_models(test,lock):
    tokens,split,drives=get_rows()
    ix=np.flatnonzero(split=="test")
    np.testing.assert_array_equal(test["token"],tokens[ix])
    drive=drives[ix]
    data=cohort("test")
    np.testing.assert_array_equal(data["token"],test["token"])
    _,y,mask=build_targets(tokens,ix,data["hard"],data["q"])
    truth,valid=labels(tokens)
    np.testing.assert_array_equal(y[:,:,:5],truth[ix])
    np.testing.assert_array_equal(mask[:,:,:5],valid[ix])
    assert mask.all()
    base=previous("test.npz",test["token"])
    out=dict(metrics={},tasks=mw.TASKS,paired={},policy={},drives={str(d):int((drive==d).sum())
             for d in np.unique(drive)},counts={k:np.bincount(y[...,j].ravel(),minlength=mw.SIZES[j]).tolist()
             for j,k in enumerate(mw.TASKS)})
    losses={}
    seed_nll={}
    for name in lock["records"]:
        z=test[name].astype(float)
        p=z.mean(0)
        losses[name]=loss(p,y,mask)
        seed_nll[name]=np.stack([score(loss(q,y,mask),drive)["nll"] for q in z])
        report=score(losses[name],drive)
        out["metrics"][name]=report
        if name in mw.POLICY:
            prop=plan(data["paths"],base,p,lock["curves"][name])
            out["policy"][name]=evaluate(data,prop,lock["cuts"][name])
        print(name,np.round(report["nll"],4),flush=True)
    for a,b in PAIRS:
        delta=score(losses[a]-losses[b],drive)
        x=np.array(delta["nll"])
        delta["relative"]=(x/np.array(out["metrics"][a]["nll"])).tolist()
        delta["drive_wins"]=(np.array([v["nll"] for v in delta["per_drive"].values()])>0).sum(0).tolist()
        delta["seed_gains"]=(seed_nll[a]-seed_nll[b]).tolist()
        out["paired"][b+"_vs_"+a]=delta
    return out


def run():
    lock=read(OUT/"locked.json")
    verify(read(OUT/"signatures.json"))
    with np.load(OUT/"test.npz") as z:
        result=evaluate_models(z,lock)
    dst=OUT/"metrics.csv"
    with dst.open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","task","nll_drive","brier_drive","nll_window","brier_window",*result["drives"]])
        for name,r in result["metrics"].items():
            for j,k in enumerate(mw.TASKS):
                w.writerow([name,k,*[r[m][j] for m in ("nll","brier","window_nll","window_brier")],
                            *[d["nll"][j] for d in r["per_drive"].values()]])
    result.update(source=sha(Path(__file__)),refs=digest([dst,OUT/"signatures.json",BASE/"test.npz"]))
    save(OUT/"eval.json",result)


if __name__=="__main__":
    run()
