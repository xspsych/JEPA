"""Refit the current and continuation regressors on identical frozen H192 states."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import argparse
import time
import zlib
import pickle
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import separate70_train as base
from separate70_train import (sha,read,write,checked,old,tv,sources,packet,design,hr,enc,
                              restore,visual,load_projection,SEEDS,diagnostic,key)
from peer70_forecast import OUT,PREV,MODES

WEIGHTS=Path("external/runs/qinmeng-peer70-v1")


def refs():
    last=read(PREV/"locked.json")
    assert last["refs"]==base.refs() and sha(PREV/"alignment.npz")==last["projection"]
    forecast=read(OUT/"forecast.json")
    files=["forecast.json",*forecast["refs"],"../separate70-v1/locked.json","../separate70-v1/alignment.npz",
           "../../../examples/wa_jepa_fusion/peer70_train.py","../../../examples/wa_jepa_fusion/separate70_replay.py",
           *["../separate70-v1/"+s for s in last["refs"]]]
    hashed={f:sha(OUT/f) for f in files}
    assert all(hashed[k]==v for k,v in forecast["refs"].items())
    return hashed


def load_h():
    info=read(PREV/"locked.json")["models"]["no_actors"]
    path=Path(info["path"])
    assert path==base.WEIGHTS/"no_actors.bin" and sha(path)==info["model"]
    return restore(path)


def common(d,src,h,added=False):
    nets,stats,_=h
    p=packet(d,src,added)
    z=visual(d,p,load_projection(),"no_actors")
    raw=design(p,hr.prepare(d,z,stats),nets)
    assert raw[0].shape==(len(d["token"]),25,525)
    return raw


def augment(raw,grid,tokens):
    index={t:i for i,t in enumerate(grid["token"])}
    if len(index)!=len(grid["token"]) or len(set(tokens))!=len(tokens) or not set(tokens)<=index.keys():
        raise ValueError("Unaligned peer observations")
    i=np.array([index[t] for t in tokens])
    short,long=grid["first"][i],grid["tail"][i]
    if short.shape!=(len(i),25,20) or long.shape!=(len(i),25,6,20):
        raise ValueError("Expected one exposure per physical path")
    x=np.concatenate([raw[0],short,short-short[:,:1]],axis=2)
    y=np.concatenate([x,raw[1][:,:,raw[0].shape[-1]:],long.reshape(len(i),25,-1)],axis=2)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite peer exposure")
    return x,y,None


def grids():
    return {m:checked(OUT/(m+"_grid.npz")) for m in MODES}


def fit_one(args):
    # Every job runs the same seed. Only the parent thread binds old.SEED.
    name,d,v,tails=args
    start=time.monotonic()
    f=old.fit(d,v,tails)
    print(name,old.SEED,round(time.monotonic()-start,2),flush=True)
    return name,f


def fit(d,raw,grid,smoke):
    views={m:augment(raw,grid[m],d["token"]) for m in MODES}
    if smoke:
        for v in views.values():
            assert v[0].shape==(791,25,565) and v[1].shape==(791,25,709)
        print("design OK",len(views),flush=True)
        return
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    if any((WEIGHTS/(m+".bin")).exists() for m in MODES):
        raise FileExistsError("Use --reuse for saved models")
    tails=old.targets(d)
    forests={m:[] for m in MODES}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for seed in SEEDS:
            with patch.object(old,"SEED",seed):
                for m,f in pool.map(fit_one,[(m,d,v,tails) for m,v in views.items()]):
                    forests[m].append(f)
    for m,runs in forests.items():
        path=WEIGHTS/(m+".bin")
        temp=path.with_suffix(".part")
        temp.write_bytes(zlib.compress(pickle.dumps(runs,protocol=5),level=1))
        temp.replace(path)
        for a,b in zip(runs,restore(path),strict=True):
            for x,y in zip(old.predict(a,views[m]),old.predict(b,views[m]),strict=True):
                np.testing.assert_array_equal(x,y)
        write(OUT/(m+".json"),dict(path=str(path),model=sha(path),config=sha(OUT/"fitting.json")))


def load_models():
    data={}
    meta={}
    for m in MODES:
        spec=read(OUT/(m+".json"))
        path=WEIGHTS/(m+".bin")
        assert path==Path(spec["path"]) and sha(path)==spec["model"] and spec["config"]==sha(OUT/"fitting.json")
        meta[m]=spec
        data[m]=restore(path)
    return data,meta


def predict(d,src,h,grid,models,added=False):
    raw=common(d,src,h,added)
    pred={}
    for m in ("no_actors",*MODES):
        v=raw if m=="no_actors" else augment(raw,grid[m],d["token"])
        runs=[old.predict(f,v) for f in (h[2] if m=="no_actors" else models[m])]
        for s,r in zip(SEEDS,runs,strict=True):
            pred[key(m,s)]=r
        pred[key(m,"mean")]=enc.average(runs)
    proposals={k:old.propose(d["paths"],*v,"replan",None) for k,v in pred.items()}
    return pred,proposals


def main(smoke,reuse):
    torch.set_num_threads(3)
    if (OUT/"locked.json").exists() and not reuse:
        raise FileExistsError("Preserve locked trial")
    signature=refs()
    data=old.load_train()
    src,h,grid=sources(),load_h(),grids()
    if not reuse:
        if not smoke:
            write(OUT/"fitting.json",dict(refs=signature,seeds=list(SEEDS),modes=list(MODES)))
        fit(data["fit"],common(data["fit"],src,h),grid,smoke)
        if smoke:
            return
    assert signature==read(OUT/"fitting.json")["refs"]
    models,meta=load_models()
    cal=data["cal"]
    _,opts=predict(cal,src,h,grid,models)
    cuts={k:tv.calibrate(v,cal["hard"],cal["q"][:,:,0]) for k,v in opts.items()}
    status=old.status(cal,opts,cuts)
    assert not any(v["lost"] for v in status.values())
    old_cuts=read(PREV/"locked.json")["thresholds"]
    for seed in (*SEEDS,"mean"):
        name=key("no_actors",seed)
        assert abs(old_cuts[name]-cuts[name])<1.e-9
    assert signature==refs()
    lock=dict(models=meta,thresholds=cuts,calibration=status,refs=signature,
              fitting=sha(OUT/"fitting.json"),seeds=list(SEEDS),primary="motion")
    if (OUT/"locked.json").exists():
        assert read(OUT/"locked.json")==lock
    else:
        write(OUT/"locked.json",lock)
    print("cuts",{k:round(cuts[k],6) for k in MODES},flush=True)
    test=data["test"]
    pred,opts=predict(test,src,h,grid,models)
    scores=diagnostic(test,pred,opts,cuts)
    assert abs(scores["no_actors"]["mae"]-read(PREV/"holdout.json")["arms"]["no_actors"]["mae"])<1.e-9
    write(OUT/"holdout.json",dict(arms=scores,locked=sha(OUT/"locked.json")))
    print("joint MAE",{k:round(scores[k]["mae"],5) for k in ("no_actors",*MODES)},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        main(args.smoke,args.reuse)
