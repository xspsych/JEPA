"""Build state by a forward scan. This entry point has no outcome or replay dependencies."""
from pathlib import Path
import json
import sys
import os
import numpy as np
from suff70_data import LAB,OUT as VIS,FX,sha,read,load,get_rows,raw_paths,distance_summary
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from qinmeng_worldmodel import scene_memory as sm

OUT=LAB/"mem70-v1"
BASE=LAB/"failure70-v1"
MARGIN=LAB/"roadmargin-v1"


def aligned(tokens,data):
    pos={t:j for j,t in enumerate(data["token"])}
    assert len(pos)==len(data["token"])==len(tokens)
    return np.array([pos[t] for t in tokens])


def observations(tokens,n):
    with load(OUT/"panel.npz") as panel,load(VIS/"inputs.npz") as old,load(VIS/"history.npz") as hist:
        for f in (old,hist):
            np.testing.assert_array_equal(f["token"],tokens[:n])
        np.testing.assert_array_equal(panel["token"],tokens[n:])
        def cat(k,f):
            return np.concatenate((f[k],panel[k])).astype(np.float32)
        prior=cat("initial",old).reshape(len(tokens),128)
        act=cat("first",old).reshape(len(tokens),25,24)
        sensor=np.concatenate((cat("ego",hist),cat("camera",hist).reshape(len(tokens),4,192)),2)
    return prior,act,sensor


def poses(tokens,n):
    pts=[]
    for name,chunk in (("poses",tokens[:n]),("eval_poses",tokens[n:])):
        meta=read(MARGIN/(name+".json"))
        assert meta["corners"]==["front_left","front_right","rear_left","rear_right"]
        with load(MARGIN/(name+".npz")) as z:
            pts.append(z["xy"][aligned(chunk,z),:,10::10,:,:])
    return np.concatenate(pts)


def tracks(objs,stamps,scene):
    summary,static,filtered=[],[],[]
    for det,t,cam in zip(objs,stamps,scene,strict=True):
        state=None
        for j in range(4):
            state=sm.update(state,det[j],t[j],cam[j],cam[j,4:6])
        snapshot=sm.update(None,det[-1],t[-1],cam[-1],cam[-1,4:6])
        static.append(snapshot.tracks)
        filtered.append(state.tracks)
        summary.append(state.ema-cam[-1])
    return np.asarray(static),np.asarray(filtered),np.asarray(summary)


def main():
    train,split,_=get_rows()
    n=len(train)
    with load(OUT/"objects.npz") as z:
        tokens,obs,stamps=z["token"],z["objects"],z["time"]
    np.testing.assert_array_equal(tokens[:n],train)
    assert len(tokens)==len(set(tokens))==2151 and (np.diff(stamps,axis=1)>0).all()
    paths=[raw_paths(train)]
    others=[]
    for tag in ("","panel"):
        path=BASE/tag/"issued.json"
        assert sha(path)==read(BASE/"signatures.json")[path.relative_to(BASE).as_posix()]
        rows=read(path)["rows"]
        others.extend(rows)
        paths.append(np.asarray([r["paths"] for r in rows.values()],np.float32))
    np.testing.assert_array_equal(others,tokens[n:])
    s,first,scene=observations(tokens,n)
    corners=poses(tokens,n)
    fixed,tracked,ema=tracks(obs,stamps,scene)
    def query(a):
        return np.concatenate([sm.query(a[j:j+64],corners[j:j+64]) for j in range(0,len(a),64)])
    act=np.concatenate((np.concatenate(paths).reshape(len(tokens),25,24),first),2)
    history=np.concatenate([scene[:,:3].reshape(len(tokens),-1),obs[:,:3].reshape(len(tokens),-1),
                            stamps[:,:3]],1)
    cache=dict(token=tokens,prior=s,action=act,current=scene[:,-1],ema=ema.astype(np.float32),
               static=query(fixed),dynamic=query(tracked),past=history.astype(np.float32),
               tracks=tracked.astype(np.float32))
    with load(FX/"inputs.npz") as f:
        np.testing.assert_array_equal(f["token"],tokens)
        cache["complete"]=f["valid"].all(1)
        assert cache["complete"][:n].all()
        for v in ("B8","C8"):
            a=f[v]
            np.testing.assert_array_equal(f["valid"],np.isfinite(a).all((2,3)))
            # Entire unknown windows are excluded from inference.
            a[~cache["complete"]]=0.
            cache[v]=distance_summary(a).astype(np.float32)
    assert all(np.isfinite(v).all() for k,v in cache.items() if k!="token")
    stats={}
    for label,ix in (("fit",np.flatnonzero(split=="fit")),("cal",np.flatnonzero(split=="cal")),
                     ("test",np.flatnonzero(split=="test")),("panel",np.arange(n,len(tokens)))):
        a=tracked[ix]
        stats[label]=dict(windows=len(a),slots=int(a[:,:,9].sum()),linked=int((a[:,:,sm.HITS]>1).sum()),
                    carried=int((a[:,:,sm.MISSED]>0).sum()),no_tracks=int((a[:,:,9].sum(1)==0).sum()),
                    incomplete=int((~cache["complete"][ix]).sum()))
    dst=OUT/"cache.npz"
    with dst.open("xb") as f:
        np.savez_compressed(f,**cache)
    files=[OUT/"PROTOCOL.md",Path(sm.__file__),Path(__file__).with_name("suff70_data.py"),
           BASE/"signatures.json",LAB/"value70-v3/labels.json"]
    for parent,names in [(VIS,["history","inputs"]),(MARGIN,["poses","eval_poses"]),
                         (OUT,["objects","panel"]),(FX,["inputs"])]:
        files.extend(parent/(name+".json") for name in names)
    meta=dict(source=sha(Path(__file__)),data=sha(dst),stats=stats,shapes={k:v.shape for k,v in cache.items()},
            refs={Path(os.path.relpath(f,OUT)).as_posix():sha(f) for f in files},
            timing="Updates in the fixed packet frame. Action-conditional queries use complete planned trajectories.")
    with dst.with_suffix(".json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2,allow_nan=False)
    print(stats)


if __name__=="__main__":
    main()
