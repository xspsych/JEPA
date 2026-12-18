"""One window per observation. The label loader is independent of model inputs."""
from pathlib import Path
import json
import numpy as np
from gsroad_eval import OUT as GS, sha

LAB=GS.parent
OUT=LAB/"suff70-v1"
CF=LAB/"failure70-v1"
FX=LAB/"roadfix-v1"
V3=LAB/"value70-v3"
TASKS=("clearance","lead","dac","hard","joint")
SIZES=(4,2,2,2,4)
BLOCKS={
    "action":(),"state":("s",),"context":("s","context"),
    "current":("s","current"),"shuffle":("s","current","shuffle"),
    "history":("s","current","past"),"B8":("s","B8"),"C8":("s","C8"),
    "endpoint":("s","end"),"endpoint_history":("s","end","current","past"),
    "endpoint_B8":("s","end","B8"),"endpoint_C8":("s","end","C8")}


def read(p):
    return json.loads(p.read_bytes())


def load(path):
    assert sha(path)==read(path.with_suffix(".json"))["data"]
    return np.load(path,allow_pickle=False)


def get_rows():
    rows=read(GS/"roster.json")["rows"]
    t,split,drive=[np.asarray([r[k] for r in rows]) for k in ("token","split","drive")]
    assert len(set(t))==1149 and len(set(drive))==19
    assert all(len(set(split[drive==d]))==1 for d in set(drive))
    return t,split,drive


def labels(tokens):
    with load(CF/"states.npz") as z, load(GS/"labels_wide.npz") as w:
        np.testing.assert_array_equal(z["token"],tokens)
        np.testing.assert_array_equal(w["token"],tokens)
        y,mask=z["y"][:,:,0],z["mask"][:,:,0].astype(bool)
        h=w["hard"]
    nearest=y[:,:,0]*20.
    clearance=np.digitize(nearest,[2.,5.,10.])
    dac=h[:,:,1]<1.-1.e-10
    target=np.stack((clearance,y[:,:,3].astype(int),dac,(h<1.-1.e-10).any(2),
                     2*(nearest<2.).astype(int)+dac),axis=2)
    valid=np.ones_like(dac)
    keep=np.stack([mask[:,:,0],mask[:,:,3],valid,valid,mask[:,:,0]],axis=2)
    assert all((target[:,:,j]<k).all() for j,k in enumerate(SIZES))
    return target.astype(np.int64),keep


def raw_paths(tokens):
    refs=read(V3/"labels.json")["files"]
    paths=[]
    for t in tokens:
        f=V3/"training"/(t+".npz")
        assert sha(f)==refs[t]
        with np.load(f) as z:
            assert str(z["token"])==t
            paths.append(z["paths"])
    return np.asarray(paths,np.float32)


def distance_summary(d):
    nearest=d[...,1:,:].min(-1)
    segments=nearest.reshape(len(d),25,4,10)
    return np.concatenate([d[:,:,0],d[:,:,1:].min(2),d[:,:,-1],segments.min(3),segments.mean(3),
                           (segments<.20).mean(3),np.maximum(.20-segments,0).mean(3)],2)


def shuffle_indices(drives):
    perm=np.arange(len(drives))
    rng=np.random.default_rng(4561)
    for drive in np.unique(drives):
        ix=np.flatnonzero(drives==drive)
        assert len(ix)>1
        seq=rng.permutation(ix)
        perm[seq]=np.roll(seq,1)
    assert np.all(perm!=np.arange(len(perm))) and (drives==drives[perm]).all()
    return perm


def features(tokens,split,drive):
    n=len(tokens)
    with load(OUT/"inputs.npz") as p,load(OUT/"history.npz") as a,load(FX/"inputs.npz") as g:
        for z in p,a,g:
            np.testing.assert_array_equal(z["token"][:n],tokens)
        assert g["valid"][:n].all()
        assert p["initial"].shape==(n,2,64) and p["end"].shape==(n,25,2,48)
        sensory=np.concatenate([a["ego"],a["camera"].reshape(n,4,-1)],axis=2)
        action=np.concatenate([raw_paths(tokens).reshape(n,25,-1),p["first"].reshape(n,25,-1)],2)
        blocks=dict(action=action,s=p["initial"].reshape(n,-1),context=p["context"],current=sensory[:,3],
                    past=sensory[:,:3].reshape(n,-1),end=p["end"].reshape(n,25,-1))
        blocks.update({k:distance_summary(g[k][:n]) for k in ("B8","C8")})
    for k,x in blocks.items():
        assert np.isfinite(x).all()
        base=x[split=="fit"].reshape(-1,x.shape[-1]).astype(float)
        value=((x-base.mean(0))/base.std(0).clip(.001)).clip(-6.,6.).astype(np.float32)
        if value.ndim==2:
            value=np.broadcast_to(value[:,None],(n,25,value.shape[-1]))
        blocks[k]=value
    return blocks,shuffle_indices(drive)


def design(blocks,perm,name):
    """Use identical column slots even in the placebo and masked conditions."""
    parts=[blocks["action"]]
    for slot in ("s","context","current","past","end","B8","C8"):
        x=blocks[slot]
        if slot in BLOCKS[name]:
            parts.append(x)
        elif slot=="past" and name=="shuffle":
            parts.append(x[perm])
        else:
            parts.append(np.zeros_like(x))
    return np.concatenate(parts,axis=2).reshape(-1,sum(p.shape[2] for p in parts))
