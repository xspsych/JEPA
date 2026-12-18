"""Predeclared capacity and dual-target comparison with frozen, concatenated inputs."""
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
import concat70_train as prior
from concat70_train import (OUT as PREV, ENC, LAB, sha,read,write,ht,hr,old,tv,enc,checked,SEEDS,key,
                            sources,packet,statistics,ordering)
from qinmeng_worldmodel import wide_horizon as wide

OUT=LAB/"wide70-v1"
WEIGHTS=Path("external/runs/qinmeng-wide70-v1")
BASE=("baseline","concat48")
SPECS={"dual256_h384":(256,384,True),"dual48_h192":(48,192,True),
       "single48_h192":(48,192,False),"dual128_h192":(128,192,True),
       "dual256_h192":(256,192,True),"dual48_h96":(48,96,True),"dual48_h48":(48,48,True)}
MODES=tuple(SPECS)


def refs():
    frozen=read(PREV/"locked.json")
    assert frozen["refs"]==prior.refs()
    assert frozen["models"]["concat48"]["model"]==sha(PREV/"concat48.bin")
    names=["PROTOCOL.md","../concat70-v1/locked.json","../concat70-v1/concat48.bin",
           "../../../qinmeng_worldmodel/wide_horizon.py","../../../examples/wa_jepa_fusion/wide70_train.py",
           *["../concat70-v1/"+s for s in frozen["refs"]]]
    return {k:sha(OUT/k) for k in names}


def load_projection():
    a=checked(OUT/"projection.npz")
    return {k:{col:a[k+"_"+col] for col in ("center","basis","scale")} for k in ("wa","dino")}


def fit_projection(p,src):
    return {name:wide.residual_projection(p[name],stats,width) for name,stats,width in (
        ("wa",src[0][0][2],512),("dino",src[3][1],384))}


@torch.inference_mode()
def design(p,x,nets):
    n=len(x["shared"])
    parts=[p["physical"]]
    for net in nets:
        h=net.hidden
        chunks=[]
        for j in range(0,n,48):
            sel=slice(j,j+48)
            state=net.start(x["shared"][sel],x["memory"][sel])
            start=state[:,None].expand(-1,25,h)
            end=net.rollout(start.reshape(-1,h),x["commands"][sel].reshape(-1,8,3))[0]
            chunks.append(end.reshape(-1,25,h).numpy())
        parts.append(np.concatenate(chunks,0))
    now=np.concatenate(parts,axis=-1)
    assert now.shape==(n,25,p["physical"].shape[-1]+2*h) and np.isfinite(now).all()
    return enc.views((now,p["tail"]))


def targets(p):
    return torch.from_numpy(np.stack([p["wa24"][:,1],p["dino24"][:,1]],axis=1))


def fit_networks(d,x,y,truth,stats,hidden,dual,smoke=False):
    constructor=partial(wide.WideHorizon,hidden=hidden,dual=dual)
    with patch.object(hr,"Horizon",constructor),patch.object(ht,"visual_loss",wide.visual_loss), \
            patch.object(ht,"EPOCHS",1 if smoke else ht.EPOCHS):
        return [ht.learner(d,x,y,truth,stats,"memory",s) for s in ht.SEEDS]


def restore(path):
    return pickle.loads(zlib.decompress(Path(path).read_bytes()))


def train_one(mode,smoke=False):
    start=time.monotonic()
    d,p,proj,truth,tails=WORK
    width,h,dual=SPECS[mode]
    z=wide.inputs(p,proj,width)
    stats=statistics(d,z)
    x=hr.prepare(d,z,stats)
    nets=fit_networks(d,x,targets(p),truth,stats,h,dual,smoke)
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
    result=dict(path=str(path),model=sha(path),width=width,hidden=h,dual=dual,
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
    WORK=d,p,load_projection(),ht.training_targets(d),old.targets(d)


def load_models(meta):
    assert set(meta)==set(MODES)
    store={}
    for name,m in meta.items():
        path=WEIGHTS/(name+".bin")
        assert path==Path(m["path"]) and sha(path)==m["model"]
        store[name]=restore(path)
    store["concat48"]=prior.restore("concat48")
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
            width=48 if mode=="concat48" else SPECS[mode][0]
            x=hr.prepare(d,wide.inputs(p,proj,width),stats)
            view=(prior.design if mode=="concat48" else design)(p,x,nets)
        runs=[old.predict(f,view) for f in forests]
        for s,v in zip(SEEDS,runs,strict=True):
            preds[key(mode,s)]=v
        preds[key(mode,"mean")]=enc.average(runs)
    proposals={k:old.propose(d["paths"],*v,"replan",None) for k,v in preds.items()}
    return preds,proposals


def diagnostic(test,pred,opts,cuts):
    metrics=enc.diagnostics(test,pred,opts,cuts)
    valid=test["present"]
    actual=old.targets(test)[valid]*test["q"][valid,:,0,None]
    for k,(now,q) in pred.items():
        metrics[k]["order"]=ordering(q[valid].max(-1),actual.max(-1))
        metrics[k]["instant"]=ordering(now[:,:,0],test["q"][:,:,0])
    return metrics


def main(smoke=False,reuse=False):
    torch.set_num_threads(3)
    signature=refs()
    if (OUT/"locked.json").exists() and not reuse:
        raise FileExistsError("Preserve the locked experiment")
    if not reuse:
        src=sources()
        fit=old.load_train()["fit"]
        p=packet(fit,src)
        proj=fit_projection(p,src)
        for width in (48,128,256):
            z=wide.inputs(p,proj,width)
            np.testing.assert_array_equal(z[:,:,:24],p["wa24"])
            np.testing.assert_array_equal(z[:,:,width//2:width//2+24],p["dino24"])
        if smoke:
            global WORK
            WORK=fit,p,proj,ht.training_targets(fit),None
            for mode in ("dual48_h48","dual256_h384"):
                train_one(mode,True)
            return
        WEIGHTS.mkdir(parents=True,exist_ok=True)
        if any((WEIGHTS/(k+".bin")).exists() for k in MODES):
            raise FileExistsError("Keep the fitted models, use --reuse to resume")
        np.savez(OUT/"projection.npz",**{k+"_"+c:v for k,z in proj.items() for c,v in z.items()})
        write(OUT/"fitting.json",dict(refs=signature,projection=sha(OUT/"projection.npz")))
        del src,p,fit
    config=read(OUT/"fitting.json")
    assert signature==config["refs"] and sha(OUT/"projection.npz")==config["projection"]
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
