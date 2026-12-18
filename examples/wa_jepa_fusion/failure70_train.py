"""Offline supervision and causal, action-conditioned prediction are separate entry points."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from advantage70_train import (OUT as BASE,sha,read,write,checked,prior,old,tv,inputs,sources,
    frozen_cnn,history_grid,packet,features)
from value70_train import score
from qinmeng_worldmodel import failure_world as fw
from qinmeng_worldmodel.recovery_actions import recover

OUT=BASE.parent/"failure70-v1"
V3=BASE.parent/"value70-v3"
SOC=BASE.parent/"social70-v2"
EPOCHS=16
MODES=fw.VARIANTS
SEEDS=fw.SEEDS
CORE=("now","shared","shuffle","cf")
ARMS=(*CORE,"uniform","sparse","no_state",*[f"cf_{s}" for s in SEEDS])
FIXED={k+"_fixed":k for k in ("now","shared","shuffle")}


def resources():
    return sources(),frozen_cnn(),history_grid(),checked(BASE/"norm.npz")


def get_ids(tokens,source):
    table={t:i for i,t in enumerate(source)}
    if len(table)!=len(source) or len(set(tokens))!=len(tokens) or not set(tokens)<=set(table):
        raise ValueError("Unaligned observations")
    return np.array([table[t] for t in tokens])


def observed(d,res,added=False):
    src,cnn,grid,stats=res
    (x,_),_,wa=inputs(d,*res,added=added)
    context=features(d,packet(d,src,added),cnn[1])
    shared=torch.cat([context["shared"],context["memory"]],1)
    assert shared.shape==(len(x),215)
    control=src[0][int(added)][4]
    first=control["first"][get_ids(d["token"],control["token"])]
    np.testing.assert_allclose(first[:,:,-1],d["camera"][:,:,11:14],rtol=0,atol=1.e-4)
    path=SOC/("panel" if added else "")
    tail=checked(path/"tail.npz")
    requests=tail["paths"][get_ids(d["token"],tail["token"])]
    return dict(context=shared,first=torch.from_numpy(fw.commands(first)),x=x,
                action=torch.from_numpy(fw.commands(requests))),wa


def label_source(d):
    # Native now, two distinct local action banks for post-4s supervision.
    token=d["token"]
    n=len(token)
    frames={r["token"]:r for r in read(V3/"roster.json")["samples"]}
    ext=read(OUT/"extension/summary.json")
    seal=read(OUT/"branch/sealed.json")
    assert len(seal["failed"])==41 and seal["error"]<1.e-7
    y=np.zeros((n,2,25,6,8))
    valid=np.zeros((n,2),bool)
    requests=np.zeros((n,2,6,8,3))
    metrics=[]
    for j,t in enumerate(token):
        with np.load(V3/"training"/(t+".npz")) as z:
            metrics.append(z["metrics"])
            if z["valid_next"]:
                cmd=np.array(frames[t]["next_path"])
                y[j,0]=z["tail"]
                valid[j,0]=True
            elif t in ext["files"]:
                f=OUT/"extension"/(t+".npz")
                assert sha(f)==ext["files"][t]
                new=checked(f)
                assert str(new["token"])==t
                np.testing.assert_allclose(new["paths"],d["paths"][j],atol=1.e-8,rtol=0)
                np.testing.assert_allclose(new["metrics"],z["metrics"],atol=1.e-7,rtol=0)
                cmd=new["next_path"]
                y[j,0]=new["tail"]
                valid[j,0]=True
            if valid[j,0]:
                requests[j,0]=np.concatenate([cmd[None],recover(cmd)])
        if t in seal["files"]:
            f=OUT/"branch"/(t+".npz")
            assert sha(f)==seal["files"][t]
            z=checked(f)
            assert z["token"].item()==t and z["version"].item()==seal["id"]
            y[j,1]=z["tail"]
            requests[j,1]=z["request"]
            valid[j,1]=True
    failure=d["hard"][:,0].min(1)<1.-1.e-10
    assert valid[failure].all()
    assert np.array_equal(valid[:,0],d["present"]|failure)
    metrics=np.array(metrics)
    np.testing.assert_allclose(score(metrics,True),d["q"][:,:,0],atol=1.e-9)
    first=np.concatenate((d["q"][:,:,:1],metrics[:,:,:7]),2)
    tail=np.concatenate((score(y,False)[...,None],y[...,:7]),-1)
    np.testing.assert_allclose(first[d["present"],:,0]*tail[d["present"],0,:,:,0].max(-1),
                               d["q"][d["present"],:,2],atol=1.e-9)
    assert np.isfinite(tail).all() and np.isfinite(first).all()
    physical=checked(OUT/"states.npz")
    idx=get_ids(token,physical["token"])
    np.testing.assert_array_equal(physical["drive"][idx],d["drive"])
    return dict(now=first,labels=tail,valid=valid,requests=fw.commands(requests),
                failure=failure,original=d["present"],state=physical["y"][idx],mask=physical["mask"][idx])


def refs():
    files=["PROTOCOL.md","states.npz","states.json","extension/summary.json","branch/sealed.json",
         "../value70-v3/labels.json","../value70-v3/roster.json","../advantage70-v1/MANIFEST.json",
         "../advantage70-v1/norm.npz","../advantage70-v1/locked.json","../predict70-v1/locked.json",
         "../advantage70-v1/cal.npz","../advantage70-v1/test.npz","../advantage70-v1/signatures.json",
         "../social70-v2/tail.npz","../social70-v2/panel/tail.npz","../social70-v2/control.npz",
         "../social70-v2/panel/control.npz","../../../qinmeng_worldmodel/failure_world.py",
         "../../../qinmeng_worldmodel/hierarchical_return.py","../../../qinmeng_worldmodel/recovery_actions.py",
         *["../../../examples/wa_jepa_fusion/"+name+".py" for name in ("failure70_train","failure70_states",
              "failure70_branch","failure70_extend","advantage70_train","predict70_train","value70_train")]]
    r={f:sha(OUT/f) for f in files}
    assert sha(OUT/"states.npz")==read(OUT/"states.json")["data"]
    assert sha(SOC/"tail.npz")==read(SOC/"tail.json")["data"]
    assert sha(SOC/"panel/tail.npz")==read(SOC/"panel/prepared.json")["refs"]["tail.npz"]
    return r


def weights(data,drives,mode):
    fail=data["failure"].numpy()
    current=fw.world_weights(drives,fail,np.ones(len(fail),bool),0 if mode=="uniform" else .25)
    valid=data["valid"].numpy().copy()
    if mode=="sparse":
        valid[fail,1]=False
        valid[fail,0]=data["original"].numpy()[fail]
    overall=fw.world_weights(drives,fail,valid.any(1),0 if mode=="uniform" else .25)
    ratio=valid/valid.sum(1,keepdims=True).clip(1)
    return current,overall[:,None]*torch.tensor(ratio,dtype=torch.float32)


def train_one(job):
    m,s=job
    t0=time.monotonic()
    torch.set_num_threads(2)
    data=torch.load(OUT/"fit.pt",weights_only=True,map_location="cpu")
    drive=np.asarray(data.pop("drive"))
    w=weights(data,drive,m)
    torch.manual_seed(s)
    net=fw.World()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    for ep in range(EPOCHS):
        order=np.random.default_rng(s+1000*ep).permutation(len(drive))
        for j in range(0,len(order),48):
            i=order[j:j+48]
            loss=fw.loss(net,data,i,w,m)
            if not torch.isfinite(loss):
                raise ArithmeticError(m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    name=f"{m}_{s}"
    file=OUT/(name+".pt")
    tmp=file.with_suffix(".part")
    torch.save(net.state_dict(),tmp)
    tmp.replace(file)
    meta=dict(path=file.name,sha=sha(file),seconds=time.monotonic()-t0,mode=m,seed=s,
              supervised=int((w[1].sum(1)>0).sum()),failed=int(((w[1].sum(1)>0)&data["failure"]).sum()))
    write(OUT/(name+".json"),meta)
    print(name,round(meta["seconds"],2),meta["supervised"],meta["failed"],flush=True)


def load_models(meta):
    nets={}
    for key,info in meta.items():
        f=OUT/(key+".pt")
        assert sha(f)==info["sha"] and f.name==info["path"]
        net=fw.World()
        net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
        nets[key]=net.eval().requires_grad_(False)
    return nets


@torch.inference_mode()
def forecast(nets,obs):
    if set(obs)!={"context","first","x","action"}:
        raise ValueError("Only observed descriptors and candidate actions belong here")
    values={}
    for name,net in nets.items():
        blocks=[]
        for j in range(0,len(obs["x"]),32):
            sl=slice(j,j+32)
            end,now,states=net.reach(*(obs[k][sl] for k in ("context","first","x")))
            terminal=net.extend(end,obs["action"][sl])
            blocks.append((now.sigmoid().numpy(),terminal.sigmoid().numpy(),states.numpy()))
        values[name]=tuple(np.concatenate(v) for v in zip(*blocks,strict=True))
    for m in MODES:
        values[m]=tuple(np.mean(v,0) for v in zip(*(values[f"{m}_{s}"] for s in SEEDS),strict=True))
    return values


def predictions(token,values,old_predictions,wa):
    np.testing.assert_array_equal(token,old_predictions["token"])
    np.testing.assert_allclose(wa,old_predictions["wa_risk"],atol=1.e-10,rtol=0)
    risk=np.maximum(old_predictions["joint_risk"],wa)
    out=dict(token=token,risk=risk)
    for m in MODES:
        a,b,c=values[m]
        out[m+"_state"]=c
        out[m+"_current_metrics"]=a
        out[m+"_future_metrics"]=b
    for name in ARMS:
        mode="cf" if name in CORE else name
        a,b,_=values[mode]
        out[name+"_now"]=a[...,0].astype(float)
        out[name+"_joint"]=fw.backup(a[...,0].astype(float),b[...,0].astype(float),name if name in CORE else "cf")
    return out


def prepare():
    signature=refs()
    d=old.load_train()["fit"]
    obs,_=observed(d,resources())
    targets=label_source(d)
    np.testing.assert_allclose(obs["action"].numpy()[targets["valid"][:,1]],
                               targets["requests"][targets["valid"][:,1],1],atol=1.e-6)
    data={k:torch.from_numpy(v.astype(np.float32) if v.dtype.kind=="f" else v) for k,v in targets.items()}
    torch.save(dict(**data,**obs,drive=d["drive"].tolist()),OUT/"fit.pt")
    meta=dict(refs=signature,fit=sha(OUT/"fit.pt"),epochs=EPOCHS,seeds=list(SEEDS),fit_tokens=list(d["token"]),
              banks=targets["valid"].sum(0).tolist(),valid=int(targets["valid"].any(1).sum()))
    write(OUT/"fitting.json",meta)
    print("training",meta["banks"],meta["valid"],flush=True)


def main(reuse):
    torch.set_num_threads(3)
    if (OUT/"locked.json").exists():
        raise FileExistsError("Already sealed")
    if not reuse:
        if (OUT/"fitting.json").exists():
            raise FileExistsError("Use --reuse for interrupted fit")
        prepare()
    config=read(OUT/"fitting.json")
    assert config["refs"]==refs() and sha(OUT/"fit.pt")==config["fit"]
    jobs=[(m,s) for s in SEEDS for m in MODES]
    todo=[(m,s) for m,s in jobs if not (OUT/f"{m}_{s}.json").exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(train_one,todo))
    meta={f"{m}_{s}":read(OUT/f"{m}_{s}.json") for m,s in jobs}
    nets=load_models(meta)
    res=resources()
    data=old.load_train()
    for part in ("cal","test"):
        d=data[part]
        obs,wa=observed(d,res)
        pred=predictions(d["token"],forecast(nets,obs),checked(BASE/(part+".npz")),wa)
        np.savez_compressed(OUT/(part+".npz"),**pred)
        if part=="cal":
            opts={m:fw.propose(d["paths"],pred[m+"_joint"],pred["risk"]) for m in ARMS}
            cuts={k:tv.calibrate(v,d["hard"],d["q"][:,:,0]) for k,v in opts.items()}
            status=old.status(d,opts,cuts)
            assert not any(v["lost"] for v in status.values())
            write(OUT/"locked.json",dict(refs=config["refs"],models=meta,arms=list(ARMS),
                 fitting=sha(OUT/"fitting.json"),cal=sha(OUT/"cal.npz"),cuts=cuts,calibration=status))
            print("cuts",cuts,flush=True)
    write(OUT/"test.json",dict(data=sha(OUT/"test.npz"),locked=sha(OUT/"locked.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--reuse",action="store_true")
    with threadpool_limits(limits=1,user_api="blas"):
        main(cli.parse_args().reuse)
