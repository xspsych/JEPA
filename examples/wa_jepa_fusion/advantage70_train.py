"""Fit two independent risk heads and two independent value heads, with a shared frozen CNN."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from predict70_train import (OUT as PREV,prior,sources,packet,features,design,old,ht,tv,enc,
                             WEIGHTS,history_grid,restore,read,write,sha,checked)
from value70_train import weights
from qinmeng_worldmodel import relative_return as rr
import advantage70_teacher as teacher

OUT=PREV.parent/"advantage70-v1"
SEEDS=rr.SEEDS
EPOCHS=18
ARMS=tuple(rr.HEADS)
CASES=(*ARMS,*[f"{a}_{s}" for s in SEEDS for a in ARMS])


def refs():
    frozen=read(PREV/"locked.json")
    assert all(sha(PREV/f)==v for f,v in frozen["refs"].items())
    paths=["PROTOCOL.md","../predict70-v1/locked.json","../predict70-v1/MANIFEST.json",
           "../../../qinmeng_worldmodel/relative_return.py",
           "../../../examples/wa_jepa_fusion/advantage70_train.py","../../../examples/wa_jepa_fusion/advantage70_teacher.py",
           "teacher/protocol.json","teacher/sealed.json","teacher/predicted.npz",
           *["../predict70-v1/"+f for f in frozen["refs"]]]
    return {k:sha(OUT/k) for k in paths}


def teacher_targets(d):
    folder=OUT/"teacher"
    seal=read(folder/"sealed.json")
    cfg=read(folder/"protocol.json")
    assert seal["protocol"]==sha(folder/"protocol.json") and seal["data"]==sha(folder/"predicted.npz")
    assert cfg["source"]==teacher.issue_digest() and cfg["split"]=="fit"
    assert cfg["heads"]==read(teacher.V3/"labels.json")["metrics"][:3]
    assert all(sha(Path(f))==v for f,v in cfg["refs"].items())
    z=checked(folder/"predicted.npz")
    assert set(d["drive"])==set(read(teacher.V3/"roster.json")["split"]["fit"])
    np.testing.assert_array_equal(d["token"],z["token"])
    np.testing.assert_allclose(d["paths"],z["paths"],rtol=0,atol=1.e-10)
    return rr.labels(torch.as_tensor(d["hard"],dtype=torch.float64),torch.from_numpy(z["logits"]))


def frozen_cnn():
    path=WEIGHTS/"cnn.bin"
    meta=read(PREV/"locked.json")["models"]["cnn"]
    assert path==Path(meta["path"]) and sha(path)==meta["model"]
    return restore(path)[:2]


def inputs(d,src,cnn,grid,stats=None,added=False):
    p=packet(d,src,added)
    nets,normalization=cnn
    x=features(d,p,normalization)
    now,full,_=design(d,p,x,nets,grid)
    n=len(now)
    assert now.shape==(n,25,565) and full.shape==(n,25,709)
    tail=np.concatenate([full[:,:,565:589].reshape(n,25,6,4),full[:,:,589:].reshape(n,25,6,20)],axis=-1)
    if stats is None:
        stats={}
        for k,v in (("x",now),("tail",tail)):
            vals=v.reshape(-1,v.shape[-1]).astype(float)
            stats[k+"_m"]=vals.mean(0).astype(np.float32)
            stats[k+"_s"]=vals.std(0).clip(.001).astype(np.float32)
    def norm(k,v):
        a=((v-stats[k+"_m"])/stats[k+"_s"]).clip(-6,6).astype(np.float32)
        assert np.isfinite(a).all()
        return torch.from_numpy(a)
    wa=old.predict(src[2][0][0],enc.views(p["prior"]))[0][:,:,1:5]
    return (norm("x",now),norm("tail",tail)),stats,wa


def prepare(d):
    src,cnn,grid=sources(),frozen_cnn(),history_grid()
    (x,u),stats,_=inputs(d,src,cnn,grid)
    y,kd=teacher_targets(d)
    q=torch.tensor(d["q"][:,:,0],dtype=torch.float32)
    valid=d["present"]
    future=old.targets(d)*d["q"][:,:,0,None]
    assert np.isfinite(future[valid]).all() and np.isnan(future[~valid]).all() and valid.sum()==266
    w=weights(d["drive"])
    wt=np.zeros_like(w)
    wt[valid]=weights(d["drive"][valid])/valid.mean()
    np.savez(OUT/"norm.npz",**stats)
    torch.save(dict(x=x,u=u,y=y,kd=kd,q=q,z=torch.tensor(future,dtype=torch.float32),
                    weight=torch.tensor(w,dtype=torch.float32),tail_weight=torch.tensor(wt,dtype=torch.float32)),
               OUT/"fit.pt")
    return dict(n=len(x),valid=int(valid.sum()),altered=int((y!=kd).sum()),teacher_coverage=[
        int((d["hard"][:,0,j]>=1.-1.e-10).sum()) for j in range(3)])


def train_one(seed):
    torch.set_num_threads(2)
    data=torch.load(OUT/"fit.pt",map_location="cpu",weights_only=True)
    x,u,w,tw=[data[k] for k in ("x","u","weight","tail_weight")]
    states={}
    metrics={}
    for name in ("truth","teacher","absolute","relative"):
        risk=name in ("truth","teacher")
        torch.manual_seed(seed)
        model=(rr.Risk if risk else rr.Return)(x.shape[-1])
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
        for epoch in range(EPOCHS):
            order=np.random.default_rng(seed+epoch*1000).permutation(len(x))
            for j in range(0,len(x),48):
                i=order[j:j+48]
                if risk:
                    logits=model(x[i])[:,1:]
                    target=data["kd" if name=="teacher" else "y"][i,1:]
                    loss=(w[i]*F.binary_cross_entropy_with_logits(logits,target,reduction="none").mean((1,2))).mean()
                else:
                    loss=rr.objective(model(x[i],u[i]),(data["q"][i],data["z"][i]),w[i],tw[i],name=="relative")
                if not torch.isfinite(loss):
                    raise ArithmeticError(name)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
        states[name]=model.state_dict()
        metrics[name]=sum(v.numel() for v in model.parameters())
        print("fit",seed,name,flush=True)
    file=OUT/f"seed_{seed}.pt"
    tmp=file.with_suffix(".part")
    torch.save(states,tmp)
    tmp.replace(file)
    return dict(path=file.name,sha=sha(file),params=metrics)


def load_models(meta):
    models=[]
    for seed in SEEDS:
        spec=meta[str(seed)]
        file=OUT/f"seed_{seed}.pt"
        assert file.name==spec["path"] and sha(file)==spec["sha"]
        data=torch.load(file,weights_only=True,map_location="cpu")
        bundle={}
        for name,state in data.items():
            model=(rr.Risk if name in ("truth","teacher") else rr.Return)(565)
            model.load_state_dict(state,strict=True)
            bundle[name]=model.eval().requires_grad_(False)
        models.append(bundle)
    return models


@torch.inference_mode()
def infer(models,payload):
    x,u=payload
    parts=[]
    for model in models:
        values={}
        for k,net in model.items():
            if k in ("teacher","truth"):
                risk=net(x).sigmoid().numpy().astype(float)
                risk[:,0]=0.
                values[k]=risk
            else:
                now,tail=net(x,u)
                values[k+"_q"]=now.numpy().astype(float)
                values[k+"_tail"]=tail.numpy().astype(float)
        values["teacher"][:,:,3]=values["truth"][:,:,3]
        parts.append(values)
    avg={k:np.mean([v[k] for v in parts],axis=0) for k in parts[0]}
    pred={}
    for suffix,part in zip(("",*[f"_{s}" for s in SEEDS]),[avg,*parts],strict=True):
        for name,(r,v) in rr.HEADS.items():
            pred[name+suffix]=(part[v+"_q"],part[v+"_tail"],part[r])
    return pred


def write_predictions(folder,d,pred,wa,prior_action=None):
    output=dict(token=d["token"],wa_risk=wa)
    if prior_action is not None:
        output["prior"]=prior_action
    for k,(q,t,r) in pred.items():
        output[k+"_instant"]=q
        output[k+"_joint"]=t
        output[k+"_value"]=t.max(-1)
        output[k+"_risk"]=r
    np.savez_compressed(folder,**output)


def main(reuse=False):
    torch.set_num_threads(3)
    if (OUT/"locked.json").exists():
        raise FileExistsError("Preserve the locked study")
    config=refs()
    data=old.load_train()
    if not reuse:
        counts=prepare(data["fit"])
        fitting=dict(refs=config,counts=counts,epochs=EPOCHS,seeds=list(SEEDS),
                     data=sha(OUT/"fit.pt"),norm=sha(OUT/"norm.npz"))
        write(OUT/"fitting.json",fitting)
        print(counts,flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            meta={str(s):m for s,m in zip(SEEDS,pool.map(train_one,SEEDS),strict=True)}
        write(OUT/"models.json",meta)
    fitting=read(OUT/"fitting.json")
    assert fitting["refs"]==config and fitting["norm"]==sha(OUT/"norm.npz")
    assert fitting["data"]==sha(OUT/"fit.pt")
    meta=read(OUT/"models.json")
    models=load_models(meta)
    src,cnn,grid,stats=sources(),frozen_cnn(),history_grid(),checked(OUT/"norm.npz")
    cal=data["cal"]
    x,_,wa=inputs(cal,src,cnn,grid,stats)
    pred=infer(models,x)
    assert tuple(pred)==CASES
    proposals={k:rr.propose(cal["paths"],*v) for k,v in pred.items()}
    cuts={k:tv.calibrate(p,cal["hard"],cal["q"][:,:,0]) for k,p in proposals.items()}
    status=old.status(cal,proposals,cuts)
    assert not any(v["lost"] for v in status.values())
    write_predictions(OUT/"cal.npz",cal,pred,wa)
    lock=dict(refs=config,arms=list(CASES),primary="joint",models=meta,thresholds=cuts,calibration=status,
              seeds=list(SEEDS),mix=rr.MIX,limit=rr.LIMIT,epochs=EPOCHS,inputs={f:sha(OUT/f) for f in
              ("norm.npz","fitting.json","models.json","cal.npz")})
    write(OUT/"locked.json",lock)
    print("thresholds",{k:round(cuts[k],5) for k in ARMS},flush=True)
    test=data["test"]
    x,_,wa=inputs(test,src,cnn,grid,stats)
    write_predictions(OUT/"test.npz",test,infer(models,x),wa)
    write(OUT/"test.json",dict(data=sha(OUT/"test.npz"),locked=sha(OUT/"locked.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        main(args.reuse)
