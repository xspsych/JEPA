"""Causal single-plan selector and sleep/wake training on matured development episodes."""
from functools import lru_cache
import hashlib
import json
import os
import pickle
from pathlib import Path
import numpy as np
from panel import OUT,BASE
from dream import curate

def read_json(file):
    return json.loads(file.read_text())

def record(file,payload):
    encoded=json.dumps(payload,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1).encode()
    if file.exists():
        if file.read_bytes()!=encoded:
            raise RuntimeError(f"Immutable publication conflicts: {file}")
        return
    temp=file.with_suffix(".pending")
    temp.write_bytes(encoded)
    temp.replace(file)

@lru_cache(maxsize=500)
def joint(token):
    with np.load(OUT/"joint"/(token+".npz")) as f:
        return {k:f[k] for k in ("paths","latent","status","cmd","ego","elapsed")}

def outcome(r):
    group=r["role"] if r["role"]!="shadow" else f"shadow{r['shard']}"
    with np.load(OUT/"outcomes"/group/(r["token"]+".npz")) as f:
        return {k:f[k] for k in ("scores","comfort","metrics","errors","target","adjacent")}

@lru_cache(maxsize=2)
def frames(log):
    return pickle.loads((OUT/"data/logs"/(log+".pkl")).read_bytes())

def follows(row,prev):
    return prev is not None and row["log"]==prev["log"] and 0<row["timestamp"]-prev["timestamp"]<550000

def matrix(sample,previous=None,last=0):
    paths=sample["paths"].astype(float)
    origin=np.zeros((4,1,3))
    delta=np.diff(np.concatenate([origin,paths],axis=1),axis=1)
    speeds=np.linalg.norm(delta[:,:,:2],axis=-1)*2
    along=speeds.sum(1)*.5
    speed=float(np.linalg.norm(sample["status"][:2]))
    accel=np.diff(speeds,axis=1)*2
    yaw_rate=np.arctan2(np.sin(delta[:,:,2]),np.cos(delta[:,:,2]))*2
    overlap=np.zeros(4)
    innovation=0.
    if previous is not None:
        def rotation(yaw):
            return np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        prior=previous["paths"][last,:,:2]@rotation(previous["ego"][2]).T + previous["ego"][:2]
        aligned=(prior-sample["ego"][:2])@rotation(sample["ego"][2])
        innovation=float(np.linalg.norm(aligned[0]))
        overlap=np.linalg.norm(aligned[None,1:] - paths[:,:-1,:2],axis=-1).mean(1)
    # Replanning changes and current observation innovation are past-only inputs.
    kin=np.column_stack([along,paths[:,-1,:2],speeds[:,0]-speed,speeds[:,-1]-speed,
                         accel.mean(1),np.abs(accel).max(1),np.abs(np.diff(accel,axis=1)).mean(1),
                         yaw_rate.mean(1),np.abs(yaw_rate).max(1),overlap])
    diff=kin-kin[0]
    interactions=np.column_stack([diff[:,0]*speed/15,diff[:,0]*float(sample["status"][2]),
                                  diff[:,0]*np.abs(paths[0,-1,2]),diff[:,-1]*min(innovation,4),
                                  diff[:,0]*int(sample["cmd"]==1)])
    motion=np.column_stack([diff,interactions])
    latent=sample["latent"].astype(float)
    # Context is common to all branches. Its interaction with branch progress survives differencing.
    visual=np.column_stack([latent-latent[0],latent[:,:8]*diff[:,0,None]])
    simple=-.08*overlap-.03*np.abs(accel).mean(1)-.06*np.abs(speeds[:,0]-speed)
    return motion,np.column_stack([motion,visual]),simple-simple[0]

def fit_model(xs,ys,weights):
    x=np.concatenate(xs)
    y=np.concatenate(ys)
    w=np.concatenate(weights)
    scale=np.maximum(np.sqrt(np.average(x*x,axis=0,weights=w)),1e-5)
    x=np.clip(x/scale,-6,6)
    # A fixed ridge penalty; no held-out labels are used to select features or thresholds.
    coef=np.linalg.solve((x.T*w)@x + np.eye(x.shape[1])*(.30*w.sum()),x.T@(w*y))
    return dict(scale=scale.tolist(),coef=coef.tolist())

def fit(rows,version):
    trained=[]
    dreams=[]
    previous=None
    for r in rows:
        j=joint(r["token"])
        obs=outcome(r)
        adjacent=follows(r,previous)
        assert adjacent==bool(obs["adjacent"])
        prev=joint(previous["token"]) if adjacent else None
        d=curate(r["token"],frames(r["log"])[r["index"]],j["paths"])
        d["token"]=r["token"]
        dreams.append(d)
        for last in range(4 if adjacent else 1):
            kin,full,_=matrix(j,prev,last)
            values=obs["scores"][last]
            # Revealed human path contributes a small bounded imitation signal,
            # counterfactual alternatives use separately identified replay rewards.
            err=obs["errors"].mean(1)
            y=values-values[0]+.015*(np.tanh(err[0])-np.tanh(err))
            synthetic=np.asarray(d["risk"])
            synthetic[d["excluded_positive"]]=1.
            relevance=.3+min(1.,4*np.ptp(values))+min(.8,abs(d["slow_probe_delta"])+np.ptp(synthetic))
            trained.append((r["token"],kin,full,y,synthetic-synthetic[0],relevance,1/(4 if adjacent else 1)))
        previous=r
    # Matched window count for uniform real replay and curated replay, with an anchor copy
    # of every matured window. Remaining draws resample hard examples with a fixed RNG.
    rng=np.random.default_rng(6107)
    keys=[r["token"] for r in rows]
    relevance={t:float(w) for t,_,_,_,_,w,_ in trained}
    p=np.array([relevance[t] for t in keys]); p/=p.sum()
    repeats={}
    for arm,prob in (("plain",None),("sleep",p)):
        extra=rng.choice(keys,size=len(keys),replace=True,p=prob)
        repeats[arm]={t:1+int((extra==t).sum()) for t in keys}
    models={}
    for label,xi,arm in (("kin",1,"plain"),("plain",2,"plain"),("fusion",2,"sleep")):
        xs=[];ys=[];weights=[]
        for entry in trained:
            token=entry[0]
            weight=repeats[arm][token]*entry[6]
            xs.append(entry[xi])
            ys.append(entry[3]-(.025*entry[4] if arm=="sleep" else 0))
            weights.append(np.full(4,weight))
        models[label]=fit_model(xs,ys,weights)
    source_dir=Path(__file__).resolve().parent
    code_hashes={f:hashlib.sha256((source_dir/f).read_bytes()).hexdigest() for f in ("dream.py","policy.py","generate.py")}
    payload=dict(version=version,models=models,train_tokens=keys,real_replay_budget=2*len(keys),sleep=dreams,
                 backbone_sha256=read_json(BASE/"open_loop_results.json")["model"]["checkpoint_sha256"],
                 code_sha256=code_hashes,train_physical=sorted({r["physical"] for r in rows}),
                 update_process=os.getpid(),seeds=[1,2,3,4])
    # Process ID is runtime provenance, separate from the immutable content identity.
    ident={k:v for k,v in payload.items() if k!="update_process"}
    payload["hash"]=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()
    dest=OUT/f"{version}.json"
    if dest.exists():
        assert read_json(dest)["hash"]==payload["hash"]
    else:
        record(dest,payload)
    return payload["hash"]

def select(name,model,sample,previous,last):
    if name=="seed1":
        return 0
    if name.startswith("fixed"):
        return int(name[-1])-1
    kin,full,rule=matrix(sample,previous,last)
    if name=="rule":
        return int(np.argmax(rule))
    m=model["models"][name]
    x=kin if name=="kin" else full
    standardized=x/np.asarray(m["scale"])
    advantages=np.clip(standardized,-6,6)@np.asarray(m["coef"])
    # Abstain on unsupported extrapolation or small predicted advantage.
    supported=(np.abs(standardized)>8).mean(axis=1)<=.20
    advantages=np.where(supported,advantages,-np.inf)
    best=int(np.argmax(advantages))
    return best if advantages[best]>.0025 else 0
