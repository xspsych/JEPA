"""Matched neural transitions with identical starts, output heads and peer-aware tree readouts."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch
import argparse
import pickle
import zlib
import time
import torch
import numpy as np
from threadpoolctl import threadpool_limits
import peer70_train as prior
from separate70_train import (sha,read,write,ht,hr,old,tv,enc,checked,SEEDS,key,sources,packet,statistics,
                              targets,restore,diagnostic,visual,load_projection,sh)
from qinmeng_worldmodel import predictor_comparison as pc

OUT=prior.OUT.parent/"predict70-v1"
PREV=prior.OUT
MODES=pc.MODES
WEIGHTS=prior.WEIGHTS.parent/"qinmeng-predict70-v1"


def external():
    return {f.as_posix():sha(f) for f in (pc.DECODER,pc.DECODER.with_name("timm_layers.py"),
            pc.FPD/"configs/inference/pro_v2.yaml",pc.FPD/"fpd_drive/model.py")}


def refs():
    locked=read(PREV/"locked.json")
    assert prior.refs()==locked["refs"]
    paths=["PROTOCOL.md","../peer70-v1/locked.json","../peer70-v1/holdout.json",
          "../../../examples/wa_jepa_fusion/predict70_train.py","../../../qinmeng_worldmodel/predictor_comparison.py",
          *["../peer70-v1/"+k for k in locked["refs"]]]
    return {f:sha(OUT/f) for f in paths}


def history_grid():
    return checked(PREV/"history_grid.npz")


def features(d,p,stats):
    return hr.prepare(d,visual(d,p,load_projection(),"no_actors"),stats)


def design(d,p,x,nets,grid):
    end=np.concatenate([p["physical"],*[pc.bank(net,x) for net in nets]],axis=2)
    return prior.augment(enc.views((end,p["tail"])),grid,d["token"])


def setup_worker():
    global WORK,LIMIT
    LIMIT=threadpool_limits(limits=1,user_api="blas")
    torch.set_num_threads(2)
    d=old.load_train()["fit"]
    p=packet(d,sources())
    z=visual(d,p,load_projection(),"no_actors")
    stats=statistics(d,z)
    for k,v in prior.load_h()[1].items():
        np.testing.assert_array_equal(stats[k],v)
    y=dict(current=targets(p),stable=torch.from_numpy(z[:,1].reshape(-1,2,24)))
    WORK=(d,p,hr.prepare(d,z,stats),y,ht.training_targets(d),stats,history_grid(),old.targets(d))


def fit_one(mode,smoke=False):
    start=time.monotonic()
    d,p,x,y,truth,stats,grid,tails=WORK
    constructor=partial(pc.ComparisonHorizon,predictor=mode)
    nets=[]
    with patch.object(hr,"Horizon",constructor),patch.object(ht,"visual_loss",sh.loss),patch.object(
            ht,"EPOCHS",1 if smoke else ht.EPOCHS):
        for seed in ht.SEEDS[:1 if smoke else 2]:
            nets.append(ht.learner(d,x,y,truth,stats,"memory",seed))
            print(mode,"neural",seed,round(time.monotonic()-start,1),flush=True)
    if smoke:
        return
    view=design(d,p,x,nets,grid)
    assert view[0].shape==(791,25,565) and view[1].shape==(791,25,709)
    forests=[]
    for seed in SEEDS:
        with patch.object(old,"SEED",seed):
            forests.append(old.fit(d,view,tails))
        print(mode,"tree",seed,round(time.monotonic()-start,1),flush=True)
    path=WEIGHTS/(mode+".bin")
    temp=path.with_suffix(".part")
    temp.write_bytes(zlib.compress(pickle.dumps((nets,stats,forests),protocol=5),level=1))
    temp.replace(path)
    copies=restore(path)
    for a,b in zip(nets,copies[0],strict=True):
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    verify=design(d,p,x,copies[0],grid)
    for m,other in zip(forests,copies[2],strict=True):
        for a,b in zip(old.predict(m,view),old.predict(other,verify),strict=True):
            np.testing.assert_array_equal(a,b)
    record=dict(path=str(path),model=sha(path),params=sum(v.numel() for v in nets[0].parameters()),
                fitting=sha(OUT/"fitting.json"),seconds=time.monotonic()-start)
    write(OUT/(mode+".json"),record)
    print("saved",mode,record["params"],flush=True)


def archived():
    info=read(PREV/"locked.json")["models"]["history"]
    original=read(prior.PREV/"locked.json")["models"]["no_actors"]
    return dict(path=info["path"],model=info["model"],neural=original["model"],
                neural_path=original["path"],params=original["params"])


def load_models(meta):
    assert set(meta)==set(MODES) and meta["hjepa"]==archived()
    assert read(OUT/"fitting.json")["external"]==external()
    pc.official_decoder()
    h,stats,_=prior.load_h()
    path=prior.WEIGHTS/"history.bin"
    assert Path(meta["hjepa"]["path"])==path and sha(path)==meta["hjepa"]["model"]
    result={"hjepa":(h,stats,restore(path))}
    for mode in MODES[1:]:
        path=WEIGHTS/(mode+".bin")
        spec=meta[mode]
        assert spec["fitting"]==sha(OUT/"fitting.json")
        assert path==Path(spec["path"]) and sha(path)==spec["model"]
        result[mode]=restore(path)
    for mode,(nets,normalization,forests) in result.items():
        assert len(nets)==2 and len(forests)==3
        for net in nets:
            assert not net.training and sum(v.numel() for v in net.parameters())==meta[mode]["params"]
            assert getattr(net,"predictor","hjepa")==mode
        for k,v in stats.items():
            np.testing.assert_array_equal(v,normalization[k])
    return result


@torch.inference_mode()
def neural(nets,x):
    runs=[]
    for net in nets:
        steps=[net(**{k:a[i:i+48] for k,a in x.items()}) for i in range(0,len(x["local"]),48)]
        now,tail,passed=[torch.cat(seq) for seq in zip(*steps,strict=True)]
        values=torch.cat([now,passed.unsqueeze(-1)],dim=-1).sigmoid()
        runs.append((values.numpy().astype(float),tail[...,0].numpy().astype(float)))
    return enc.average(runs)


def predict(d,src,grid,models,added=False):
    p=packet(d,src,added)
    x=features(d,p,models["hjepa"][1])
    pred={}
    for mode in MODES:
        nets,stats,forests=models[mode]
        view=design(d,p,x,nets,grid)
        runs=[old.predict(m,view) for m in forests]
        for seed,v in zip(SEEDS,runs,strict=True):
            pred[key(mode,seed)]=v
        pred[key(mode,"mean")]=enc.average(runs)
        pred[mode+"_net"]=neural(nets,x)
    proposals={k:old.propose(d["paths"],*v,"replan",None) for k,v in pred.items()}
    return pred,proposals


def main(smoke,reuse):
    torch.set_num_threads(3)
    config=dict(refs=refs(),external=external(),seeds=list(SEEDS),predictors=list(ht.SEEDS),epochs=ht.EPOCHS)
    if smoke:
        setup_worker()
        for m in MODES[1:]:
            fit_one(m,True)
        return
    if not reuse:
        if (OUT/"locked.json").exists() or (OUT/"fitting.json").exists():
            raise FileExistsError("Use --reuse for the existing fit")
        WEIGHTS.mkdir(exist_ok=True,parents=True)
        if any((WEIGHTS/(k+".bin")).exists() for k in MODES[1:]):
            raise FileExistsError("Unexpected weights")
        write(OUT/"fitting.json",config)
    assert read(OUT/"fitting.json")==config
    todo=[m for m in MODES[1:] if not (OUT/(m+".json")).exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=3,initializer=setup_worker) as pool:
            list(pool.map(fit_one,todo))
    meta={"hjepa":archived(),**{m:read(OUT/(m+".json")) for m in MODES[1:]}}
    models=load_models(meta)
    src,grid=sources(),history_grid()
    all_data=old.load_train()
    cal=all_data["cal"]
    _,opts=predict(cal,src,grid,models)
    cuts={k:tv.calibrate(p,cal["hard"],cal["q"][:,:,0]) for k,p in opts.items()}
    status=old.status(cal,opts,cuts)
    assert not any(v["lost"] for v in status.values())
    ref=read(PREV/"locked.json")["thresholds"]
    for seed in (*SEEDS,"mean"):
        assert abs(cuts[key("hjepa",seed)]-ref[key("history",seed)])<1.e-9
    assert config["refs"]==refs() and config["external"]==external()
    lock=dict(**config,thresholds=cuts,models=meta,calibration=status,fitting=sha(OUT/"fitting.json"))
    if (OUT/"locked.json").exists():
        assert read(OUT/"locked.json")==lock
    else:
        write(OUT/"locked.json",lock)
    print("cuts",cuts,flush=True)
    d=all_data["test"]
    pred,opts=predict(d,src,grid,models)
    scores=diagnostic(d,pred,opts,cuts)
    assert abs(scores["hjepa"]["mae"]-read(PREV/"holdout.json")["arms"]["history"]["mae"])<1.e-9
    write(OUT/"holdout.json",dict(arms=scores,locked=sha(OUT/"locked.json")))
    print("joint MAE",{m:round(scores[m]["mae"],5) for m in MODES},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        main(args.smoke,args.reuse)
