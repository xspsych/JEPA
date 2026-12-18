"""Compare proper scores using matched windows and equal weight per held-out drive."""
from pathlib import Path
import csv
import json
import numpy as np
from suff70_data import OUT,SIZES,TASKS,BLOCKS,load,sha,read,get_rows,labels

PAIRS=(("action","state"),("state","context"),("state","current"),("state","history"),
       ("current","history"),("shuffle","history"),("state","B8"),("state","C8"),
       ("state","endpoint"),("endpoint","endpoint_history"),("endpoint","endpoint_B8"),("endpoint","endpoint_C8"))


def scores(preds,y,valid):
    assert preds.shape[:-1]==y.shape[:-1]
    out=[]
    for j,p in enumerate(np.split(preds.astype(float),np.cumsum(SIZES)[:-1],axis=-1)):
        assert np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(-1),1.,atol=2.e-6)
        truth=np.eye(SIZES[j])[y[...,j]]
        nll=-np.log((p*truth).sum(-1).clip(1.e-12,1.))
        brier=((p-truth)**2).sum(-1)
        keep=valid[...,j]
        assert (keep.sum(1)>0).all()
        out.append(np.stack([np.sum(keep*m,1)/keep.sum(1) for m in (nll,brier)],1))
    return np.stack(out,1)


def summary(measures,drive):
    per={str(k):measures[drive==k].mean(0) for k in np.unique(drive)}
    return np.stack(list(per.values())).mean(0),per


def run():
    tokens,split,drives=get_rows()
    test=split=="test"
    ref,mask=labels(tokens)
    joined={}
    single={}
    metric=("nll","brier","ridge_brier")
    with load(OUT/"predictions.npz") as z:
        y,m,drive=z["target"],z["mask"],z["drive"]
        np.testing.assert_array_equal(z["token"],tokens[test])
        np.testing.assert_array_equal(drives[test],drive)
        np.testing.assert_array_equal(y,ref[test])
        np.testing.assert_array_equal(m,mask[test])
        assert m.all() and len(np.unique(drive))==3
        for key in BLOCKS:
            v=z[key].astype(float)
            single[key]=np.stack([summary(scores(p,y,m),drive)[0] for p in v])
            main=scores(v.mean(0),y,m)
            ridge=scores(z[key+"_ridge"],y,m)
            joined[key]=np.concatenate((main,ridge[...,1:]),2)
    prior=read(OUT/"predictions.json")
    per_arm={}
    reports=[]
    diffs={}
    def report(k,a):
        avg,groups=summary(a,drive)
        for d,v in [("mean",avg),*groups.items()]:
            for task,values in zip(TASKS,v):
                reports.append(dict(arm=k,drive=d,task=task,**dict(zip(metric,values.tolist()))))
        return {task:dict(zip(metric,values.tolist())) for task,values in zip(TASKS,avg)}
    for k,v in joined.items():
        per_arm[k]=report(k,v)
    for old,new in PAIRS:
        name=new+"_vs_"+old
        delta=joined[old]-joined[new]
        avg,groups=summary(delta,drive)
        entry=report(name,delta)
        for j,task in enumerate(TASKS):
            base=per_arm[old][task]["nll"]
            entry[task].update(relative_nll=float(avg[j,0]/base),
                seed_gains=(single[old][:,j,0]-single[new][:,j,0]).tolist(),
                drive_gains={k:float(v[j,0]) for k,v in groups.items()},
                brier_drive_gains={k:float(v[j,1]) for k,v in groups.items()},
                ridge_drive_gains={k:float(v[j,2]) for k,v in groups.items()})
        diffs[name]=entry
        print(name,"NLL %",[round(entry[t]["relative_nll"]*100,2) for t in TASKS],
              "drives",[(np.array(list(entry[t]["drive_gains"].values()))>0).sum().item() for t in TASKS])
    dst=OUT/"metrics.csv"
    with dst.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(reports[0]))
        w.writeheader()
        w.writerows(reports)
    data=dict(source=sha(Path(__file__)),csv=sha(dst),predictions=sha(OUT/"predictions.json"),
              drives={str(k):int((drive==k).sum()) for k in np.unique(drive)},
              counts={k:np.bincount(y[...,j].ravel(),minlength=SIZES[j]).tolist() for j,k in enumerate(TASKS)},
              seed_ids=prior["seeds"],mean=per_arm,improvements=diffs)
    with (OUT/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
