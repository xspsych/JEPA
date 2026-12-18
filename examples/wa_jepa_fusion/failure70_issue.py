"""Freeze policies using current observations, imagined continuations and pre-existing guards."""
from pathlib import Path
import os
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from query70_issue import panels
from advantage70_issue import ARCHIVE,CONTROLS
from failure70_train import (OUT,BASE,read,write,sha,checked,refs,fw,resources,load_models,observed,
                             forecast,predictions,ARMS,CORE,FIXED)


def decide(paths,pred,controls,cuts):
    risk=pred["risk"]
    picks=dict(controls)
    audit={}
    for k in (*ARMS,*FIXED):
        m=FIXED.get(k,k)
        cut=cuts["cf" if k in FIXED else k]
        p=fw.propose(paths,pred[m+"_joint"],risk)
        selected=p.select(cut)
        for suffix,ref in (("","history"),("_plus","fpd_1718")):
            if suffix and k not in CORE:
                continue
            keep=controls[ref]
            act=np.where(keep,keep,selected)
            free=keep==0
            active=act!=keep
            assert np.all(risk[np.where(active)[0],act[active]]<=fw.LIMIT)
            picks[k+suffix]=act
            audit[k+suffix]=dict(free=int(free.sum()),feasible=int((free&p.eligible[:,1:].any(1)).sum()),
               positive=int((free&(p.margin>1.e-10)).sum()),threshold=cut,added=int(active.sum()))
    return picks,audit


def issue(added,res,models,lock):
    tag="panel" if added else ""
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    d,rows,_,initial,source=panels(added)
    old=read(ARCHIVE/tag/"issued.json")
    assert list(rows)==list(old["rows"])
    assert all(sha(ARCHIVE/tag/k)==v for k,v in old["refs"].items())
    controls={k:np.array([r["choices"][k]["action"] for r in old["rows"].values()]) for k in CONTROLS}
    previous=BASE/tag/"predicted.npz"
    assert sha(previous)==read(BASE/tag/"issued.json")["refs"]["predicted.npz"]
    obs,wa=observed(d,res,added)
    pred=predictions(d["token"],forecast(models,obs),checked(previous),wa)
    pred["prior"]=initial
    acts,gate=decide(d["paths"],pred,controls,lock["cuts"])
    if added:
        acts["combined_repair"]=initial
    for k,choices in acts.items():
        np.testing.assert_array_equal(choices[initial!=0],initial[initial!=0])
    for j,row in enumerate(rows.values()):
        row["choices"]={name:dict(action=int(a[j])) for name,a in acts.items()}
    np.savez_compressed(folder/"predicted.npz",**pred)
    files=[OUT/k for k in lock["refs"]]+[OUT/m["path"] for m in lock["models"].values()]
    files.extend([OUT/"locked.json",OUT/"fitting.json",folder/"predicted.npz",Path(__file__),previous,
                  source/"issued.json",ARCHIVE/tag/"issued.json",BASE/tag/"issued.json"])
    signed={Path(os.path.relpath(f.resolve(),folder)).as_posix():sha(f) for f in files}
    write(folder/"issued.json",dict(rows=rows,arms=list(acts),refs=signed,gate=gate))
    print(tag or "main",len(rows),len(acts),{k:v["added"] for k,v in gate.items()},flush=True)


def main():
    torch.set_num_threads(3)
    lock=read(OUT/"locked.json")
    assert refs()==lock["refs"] and sha(OUT/"cal.npz")==lock["cal"]
    if any((f/"results.json").exists() for f in (OUT,OUT/"panel")):
        raise FileExistsError("Preserve the sealed policies")
    models=load_models(lock["models"])
    res=resources()
    for added in (False,True):
        issue(added,res,models,lock)
    write(OUT/"signatures.json",{k:sha(OUT/k) for k in ("issued.json","panel/issued.json",
           "locked.json","cal.npz","test.npz","test.json","fitting.json")})


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
