"""Align frozen WA packet features and separate teacher transitions on physical drives."""
from pathlib import Path
import numpy as np
import torch
from value70_train import LAB,read,write,sha,load_train,log_frames,score
from qinmeng_worldmodel import hierarchical_return as hr

OUT=LAB/"horizon70-v1"
V3=LAB/"value70-v3"
V6=LAB/"distill70-v6"


def contexts():
    meta=read(OUT/"context.json")
    assert sha(OUT/"context.npz")==meta["data"]
    assert sha(V3/"roster.json")==meta["source"]["train"]
    assert sha(Path(__file__).with_name("horizon70_context.py"))==meta["source"]["code"]
    with np.load(OUT/"context.npz",allow_pickle=False) as z:
        assert len(set(z["token"]))==len(z["x"])==1857
        return dict(zip(z["token"],z["x"],strict=True))


def coordinates(pooled,d):
    return np.stack([pooled[t] for t in d["token"]])


def train_stats(d,pooled):
    from sklearn.utils.extmath import randomized_svd
    x=coordinates(pooled,d)
    v=x[:,:,1].reshape(len(x),-1).astype(np.float64)
    center=v.mean(0)
    _,s,vt=randomized_svd(v-center,n_components=hr.DIM,n_iter=6,random_state=7001)
    stats=dict(center=center.astype(np.float32),basis=vt.T.astype(np.float32),
               scale=(s/np.sqrt(len(x))).clip(.0001).astype(np.float32))
    z=hr.compress(x,stats)
    for name,val in hr.raw(d,z).items():
        flat=val.reshape(-1,val.shape[-1])
        stats[name+"_m"]=flat.mean(0,dtype=float).astype(np.float32)
        stats[name+"_s"]=flat.std(0,dtype=float).clip(.001).astype(np.float32)
    return stats


def true_actions(frames,i):
    poses=frames[i:i+17]
    assert len(poses)==17
    q=np.asarray([p["ego2global_rotation"] for p in poses],float)
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    yaw=np.arctan2(2.*(w*z-x*y),1.-2.*(y*y+z*z))
    xy=np.asarray([p["ego2global_translation"][:2] for p in poses],float)
    angle=yaw-yaw[0]
    c,s=np.cos(yaw[0]),np.sin(yaw[0])
    local=(xy-xy[0])@np.array([[c,-s],[s,c]])
    motion=hr.actions(np.column_stack([local[1:],angle[1:]]))
    times=np.diff([p["timestamp"] for p in poses])
    return motion,np.cumprod((times>400000)&(times<550000)).astype(bool)


def training_targets(d):
    """Ground truth lives outside the forward path. Do not interpolate missing endpoints."""
    rows={r["token"]:r for r in read(V3/"roster.json")["samples"]}
    n=len(d["token"])
    keys={(rows[t]["log"],rows[t]["i"]):j for j,t in enumerate(d["token"])}
    assert len(keys)==n and len({rows[t]["split"] for t in d["token"]})==1
    links=np.full((n,len(hr.TIMES)),-1,dtype=int)
    motion=np.empty((n,16,3))
    target=np.zeros((n,25,6,2))
    for j,t in enumerate(d["token"]):
        r=rows[t]
        frames=log_frames(r["file"])
        assert frames[r["i"]]["token"]==t and r["drive"]==d["drive"][j]
        motion[j],valid=true_actions(frames,r["i"])
        for k,offset in enumerate(hr.TIMES):
            m=keys.get((r["log"],r["i"]+offset))
            if m is not None and valid[offset-1]:
                assert frames[r["i"]+offset]["token"]==d["token"][m]
                links[j,k]=m
        if d["present"][j]:
            with np.load(V3/"training"/(t+".npz")) as z:
                tail=z["tail"]
            target[j,:,:,0]=d["q"][j,:,0,None]*score(tail,False)
            target[j,:,:,1]=(d["hard"][j].min(-1,keepdims=True)>=1.-1.e-10)&(tail[:,:,:4].min(-1)>=1.-1.e-10)
            np.testing.assert_allclose(target[j,:,:,0].max(1),d["q"][j,:,2],atol=1.e-10)
    # Immediate logits predict current utility and four relative regression events.
    lost=d["hard"]<d["hard"][:,:1]-1.e-10
    current=np.concatenate([d["q"][:,:,:1],lost],axis=2)
    assert np.isfinite(target).all() and np.isfinite(current).all()
    return dict(links=links,logged=motion,now=current,joint=target)


def inputs(d,pooled,stats):
    z=hr.compress(coordinates(pooled,d),stats)
    return hr.prepare(d,z,stats),torch.tensor(z[:,1],dtype=torch.float32)


def nomination(d):
    from qinmeng_worldmodel import distill_rank as dr
    assert read(V6/"locked.json")["model"]==sha(V6/"student.npz")
    with np.load(V6/"student.npz",allow_pickle=False) as file:
        a=dr.predict(dict(file),dr.features(d["paths"],d["camera"],d["history"]))
    return dr.shortlist(a["multi"])
