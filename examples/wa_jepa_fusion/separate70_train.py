"""Motion-separated prediction with signed prior controls. Ground truth vehicles are fit labels only."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch
import argparse
import pickle
import time
import zlib

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import wide70_train as previous
from wide70_train import (OUT as PREV, ENC, LAB, sha,read,write,ht,hr,old,tv,enc,checked,SEEDS,key,
                            sources,packet,statistics,ordering,design,targets,restore,diagnostic)
from value70_train import log_frames,DEST as LABELS
from qinmeng_worldmodel import separate_horizon as sh

OUT=LAB/"separate70-v1"
WEIGHTS=Path("external/runs/qinmeng-separate70-v1")
BASE=("baseline","dual48_h192","single48_h192")
SPECS=sh.SPECS
MODES=tuple(SPECS)


def refs():
    frozen=read(PREV/"locked.json")
    assert frozen["refs"]==previous.refs()
    names=["PROTOCOL.md","../wide70-v1/locked.json","../value70-v3/roster.json",
           "../../../qinmeng_worldmodel/separate_horizon.py","../../../examples/wa_jepa_fusion/separate70_train.py",
           *["../wide70-v1/"+s for s in frozen["refs"]]]
    return {k:sha(OUT/k) for k in names}


def load_projection():
    return checked(OUT/"alignment.npz")


def fit_projection(p,fit):
    return sh.fit_ego(fit["history"],p)


def annotated(d,split):
    rows=[r for r in read(LABELS/"roster.json")["samples"] if r["split"]==split]
    assert [r["token"] for r in rows]==list(d["token"])
    labels,counts=[],[]
    for r in rows:
        frame=log_frames(r["file"])[r["i"]]
        assert frame["token"]==r["token"]
        y,n=sh.vehicle_cells(frame)
        labels.append(y)
        counts.append(n)
    return np.stack(labels),np.asarray(counts)


def visual(d,p,proj,mode):
    if mode in BASE:
        return np.concatenate([p["wa24"],p["dino24"]],axis=2)
    return sh.observed(d,p,proj,mode)


def supervision(p,z,labels):
    return dict(current=targets(p),stable=torch.from_numpy(z[:,1].reshape(-1,2,24)),
                labels=labels,weight=sh.actor_weight(labels))


def fit_networks(d,x,y,truth,stats,mode,smoke=False):
    constructor=partial(sh.SeparateHorizon,variant=mode)
    with patch.object(hr,"Horizon",constructor),patch.object(ht,"visual_loss",sh.loss), \
            patch.object(ht,"EPOCHS",1 if smoke else ht.EPOCHS):
        return [ht.learner(d,x,y,truth,stats,"memory",s) for s in ht.SEEDS]


def train_one(mode,smoke=False):
    start=time.monotonic()
    d,p,proj,truth,tails,labels=WORK
    z=visual(d,p,proj,mode)
    stats=statistics(d,z)
    x=hr.prepare(d,z,stats)
    nets=fit_networks(d,x,supervision(p,z,labels),truth,stats,mode,smoke)
    view=design(p,x,nets)
    print("predictor",mode,view[0].shape,round(time.monotonic()-start,1),flush=True)
    if smoke:
        return
    forests=[]
    for seed in SEEDS:
        with patch.object(old,"SEED",seed):
            forests.append(old.fit(d,view,tails))
    path=WEIGHTS/(mode+".bin")
    temp=path.with_suffix(".part")
    temp.write_bytes(zlib.compress(pickle.dumps((nets,stats,forests),protocol=5),level=1))
    temp.replace(path)
    new=restore(path)
    for a,b in zip(nets,new[0],strict=True):
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    check=design(p,hr.prepare(d,z,new[1]),new[0])
    np.testing.assert_array_equal(check[0],view[0])
    for original,copy in zip(forests,new[2],strict=True):
        for a,b in zip(old.predict(original,view),old.predict(copy,check),strict=True):
            np.testing.assert_array_equal(a,b)
    result=dict(path=str(path),model=sha(path),width=48,hidden=192,spec=list(SPECS[mode]),
                params=sum(v.numel() for v in nets[0].parameters()),tree_input=view[0].shape[-1],
                seconds=time.monotonic()-start)
    write(OUT/(mode+".json"),dict(model=result,config=sha(OUT/"fitting.json")))
    print("saved",mode,round(result["seconds"],1),flush=True)
    return result


def fit_worker():
    global WORK, LIMIT
    LIMIT=threadpool_limits(limits=1,user_api="blas")
    torch.set_num_threads(2)
    d=old.load_train()["fit"]
    src=sources()
    p=packet(d,src)
    labels=annotated(d,"fit")[0]
    assert read(OUT/"fitting.json")["labels"]==label_hash(labels)
    WORK=d,p,load_projection(),ht.training_targets(d),old.targets(d),torch.from_numpy(labels)


def label_hash(y):
    import hashlib
    return hashlib.sha256(y.tobytes()).hexdigest()


def load_models(meta):
    assert set(meta)==set(MODES)
    store={}
    for name,m in meta.items():
        path=WEIGHTS/(name+".bin")
        assert path==Path(m["path"]) and sha(path)==m["model"]
        store[name]=restore(path)
    original=read(PREV/"locked.json")
    for k in BASE[1:]:
        ref=original["models"][k]
        path=Path(ref["path"])
        assert path==previous.WEIGHTS/(k+".bin") and sha(path)==ref["model"]
        store[k]=restore(path)
    return store


def predictions(d,src,proj,models,added=False):
    p=packet(d,src,added)
    preds={}
    for mode in (*BASE,*MODES):
        if mode=="baseline":
            forests=src[2][0]
            view=enc.views(p["prior"])
        else:
            nets,stats,forests=models[mode]
            x=hr.prepare(d,visual(d,p,proj,mode),stats)
            view=design(p,x,nets)
        runs=[old.predict(f,view) for f in forests]
        for s,v in zip(SEEDS,runs,strict=True):
            preds[key(mode,s)]=v
        preds[key(mode,"mean")]=enc.average(runs)
    proposals={k:old.propose(d["paths"],*v,"replan",None) for k,v in preds.items()}
    return preds,proposals


def main(smoke=False,reuse=False):
    torch.set_num_threads(3)
    signature=refs()
    if (OUT/"locked.json").exists() and not reuse:
        raise FileExistsError("Preserve the locked experiment")
    if not reuse:
        src=sources()
        fit=old.load_train()["fit"]
        p=packet(fit,src)
        proj=fit_projection(p,fit)
        labels,counts=annotated(fit,"fit")
        print("fit vehicle observations",counts.sum(0).tolist(),flush=True)
        for mode in MODES:
            z=visual(fit,p,proj,mode)
            assert z.shape==(791,2,48) and np.isfinite(z).all()
        if smoke:
            global WORK
            WORK=fit,p,proj,ht.training_targets(fit),None,torch.from_numpy(labels)
            for mode in ("split","joint","split_wa"):
                train_one(mode,True)
            return
        WEIGHTS.mkdir(parents=True,exist_ok=True)
        if any((WEIGHTS/(k+".bin")).exists() for k in MODES):
            raise FileExistsError("Keep the fitted models, use --reuse to resume")
        np.savez(OUT/"alignment.npz",**proj)
        write(OUT/"fitting.json",dict(refs=signature,projection=sha(OUT/"alignment.npz"),labels=label_hash(labels),counts=counts.sum(0).tolist()))
        del src,p,fit
    config=read(OUT/"fitting.json")
    assert signature==config["refs"] and sha(OUT/"alignment.npz")==config["projection"]
    todo=[k for k in MODES if not (OUT/(k+".json")).exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=3,initializer=fit_worker) as pool:
            list(pool.map(train_one,todo))
    meta={}
    for m in MODES:
        link=read(OUT/(m+".json"))
        assert link["config"]==sha(OUT/"fitting.json")
        meta[m]=link["model"]
    models=load_models(meta)
    proj=load_projection()
    src=sources()
    data=old.load_train()
    cal,test=data["cal"],data["test"]
    _,proposals=predictions(cal,src,proj,models)
    cuts={k:tv.calibrate(v,cal["hard"],cal["q"][:,:,0]) for k,v in proposals.items()}
    status=old.status(cal,proposals,cuts)
    assert not any(v["lost"] for v in status.values())
    prev=read(PREV/"locked.json")
    for mode in BASE:
        for seed in (*SEEDS,"mean"):
            k=key(mode,seed)
            assert abs(cuts[k]-prev["thresholds"][k])<1.e-9
    assert signature==refs()
    lock=dict(refs=signature,models=meta,thresholds=cuts,calibration=status,
              fitting=sha(OUT/"fitting.json"),projection=config["projection"],
              seeds=SEEDS,predictor_seeds=ht.SEEDS,epochs=ht.EPOCHS)
    if (OUT/"locked.json").exists():
        assert lock==read(OUT/"locked.json")
    else:
        write(OUT/"locked.json",lock)
    print("cuts",{m:round(cuts[m],5) for m in (*BASE,*MODES)},flush=True)
    pred,opts=predictions(test,src,proj,models)
    metrics=diagnostic(test,pred,opts,cuts)
    write(OUT/"holdout.json",dict(arms=metrics,locked=sha(OUT/"locked.json")))
    print("joint MAE",{k:round(metrics[k]["mae"],5) for k in (*BASE,*MODES)},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--reuse",action="store_true")
    args=cli.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        main(args.smoke,args.reuse)
