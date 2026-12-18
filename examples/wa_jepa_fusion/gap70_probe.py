"""Discrimination on the identical QinMeng bank. Never produce or select a policy."""
import csv
from pathlib import Path
import numpy as np
from gap70_issue import QM, OUT, LAB, read, sha, save, checksum


def macro(y,s):
    w=[]
    for a,b in zip(y,s,strict=True):
        if np.any(a) and not np.all(a):
            gap=b[a,None]-b[~a][None,:]
            w.append(float(((gap>0)+.5*(gap==0)).mean()))
    return dict(informative=len(w),auc=float(np.mean(w)) if w else None)


def main():
    info=read(OUT/"protocol.json")
    assert checksum(info["identity"])==info["version"]
    ref=read(OUT/"issued.json")
    assert sha(OUT/"protocol.json")==ref["protocol"]
    assert sha(QM/"issued.json")==info["identity"]["prior"]
    assert sha(QM/"predicted.npz")==read(QM/"issued.json")["refs"]["predicted.npz"]
    scores=read(OUT/"comparison.json")
    assert sha(OUT/"qm.csv")==scores["refs"]["qm.csv"]
    hard=info["identity"]["heads"][:3]
    inp=read(QM/"issued.json")["rows"]
    z=np.load(QM/"predicted.npz")
    with (OUT/"qm.csv").open(encoding="utf-8-sig") as f:
        qm={r["token"]:r for r in csv.DictReader(f)}
    all_rows=ref["rows"]
    assert qm.keys()==all_rows.keys() and len(qm)==550
    fp={}
    for t,r in all_rows.items():
        assert r["stage"]==inp[t]["stage"] and r["version"]==info["version"]
        raw=np.asarray(r["diagnostic"])
        assert raw.shape==(2,25,6) and np.isfinite(raw).all()
        fp[t]=1./(1.+np.exp(raw[:,:,:3]))
    nets={"release":{t:v[0] for t,v in fp.items()},"pool_score":{t:v[1] for t,v in fp.items()}}
    nets["cf"]=dict(zip(z["token"],z["cf_current_metrics"][...,1:4],strict=True))
    nets["dual"]=dict(zip(z["token"],z["risk"][...,:3],strict=True))
    # cf and release are absolute failure probes. The dual veto predicts regression vs A.
    actual={}
    for a,x in nets.items():
        if a=="dual":
            continue
        act=np.array([x[t][inp[t]["choices"]["cf"]["action"]] for t in qm])
        truth=np.array([[float(row[k]) for k in hard] for row in qm.values()])<1.-1.e-10
        actual[a]={k:macro([truth[:,i]],[act[:,i]]) for i,k in enumerate(hard)}
        actual[a]["any"]=macro([truth.any(1)],[act.max(1)])
    grid=read(LAB/"recover70-v2/grids.json")
    assert sha(LAB/"recover70-v2/grids.json")==read(LAB/"recover70-v2/oracle.json")["table"]
    bank=read(LAB/"recover70-v2/bank.json")["rows"]
    assert all(bank[t]["paths"]==inp[t]["paths"] for t in grid["ids"])
    assert len(grid["ids"])==218 and set(grid["ids"])<=set(qm)
    metrics={}
    for subset in ("all","original_failed","original_passed"):
        result={}
        for name,x in nets.items():
            if name=="dual" and subset!="original_passed":
                continue
            stats={}
            for i,key in enumerate([*hard,"any"]):
                ys,rs=[],[]
                for t,js in grid["ids"].items():
                    assert js[0]==0 and len(js)==(9 if inp[t]["stage"] else 25)
                    labels=np.array(grid["hard"][t])[:,:3]<1.-1.e-10
                    risk=x[t][js]
                    y=labels[:,i] if i<3 else labels.any(1)
                    r=risk[:,i] if i<3 else risk.max(1)
                    if subset=="original_passed":
                        if y[0]:
                            continue
                        y,r=y[1:],r[1:]
                    if subset=="original_failed" and not y[0]:
                        continue
                    ys.append(y)
                    rs.append(r)
                stats[key]=macro(ys,rs)
            result[name]=stats
        metrics[subset]=result
        print(subset,[(a,[(v["informative"],round(v["auc"] or 0,3)) for v in s.values()]) for a,s in result.items()])
    print("chosen",[(a,[round(v["auc"],3) for v in s.values()]) for a,s in actual.items()])
    save(OUT/"probe.json",dict(source=sha(Path(__file__)),heads=hard,pilot_macro=metrics,
        across_550=actual,notes="Within-window AUC on 218 pilot windows. Across-window AUC on the frozen 550 choices. No threshold fitting or action selection.",
        refs={f:sha(OUT/f) for f in ("protocol.json","issued.json","comparison.json","qm.csv",
            "../recover70-v2/grids.json","../recover70-v2/bank.json","../failure70-v1/issued.json","../failure70-v1/predicted.npz")}))


if __name__=="__main__":
    main()
