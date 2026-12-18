"""Nested drive cross-fitting. Perception never receives the supervised match or the future."""
from pathlib import Path
import pickle
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
import social70_motion as sm
from separate70_vehicles import (SOC,OUT as PREV,sha,read,write,bank,enc,checked,SEEDS,
                                  features_for_actor,sr,log_frames,LABELS,matches)
from qinmeng_worldmodel import social_clearance as sc

OUT=PREV.parent/"peer70-v1"
MODES=("static","tracks","history","motion")


def folds(group):
    group=np.asarray(group)
    ids=np.unique(group[group>=0])
    if len(ids)<3 or not np.array_equal(ids,np.arange(len(ids))) or np.any(group<-1):
        raise ValueError("Need at least three numbered groups and -1 for external observations")
    for outer in [*ids,-1]:
        test=group==outer
        fit=(group>=0)&~test
        inner=[(fit & (group!=g),group==g) for g in ids if g!=outer]
        yield int(outer),fit,test,inner


def observed():
    meta=read(SOC/"actors.json")
    assert meta["data"]==sha(SOC/"actors.npz") and meta["roster"]==sha(LABELS/"roster.json")
    assert meta["source"]==sha(Path(sm.__file__)) and meta["module"]==sha(Path(sr.__file__))
    assert read(SOC/"panel/prepared.json")["refs"]["actors.npz"]==sha(SOC/"panel/actors.npz")
    banks=[bank(enc.B)]
    data=[]
    rows=[]
    for folder,offset,ctrl,ref in ((SOC,0,"detect.json","data"),(SOC/"panel",1857,"vision.json","detect")):
        assert sha(folder/"detect.npz")==read(folder/ctrl)[ref]
        a=checked(folder/"actors.npz")
        d=checked(folder/"detect.npz")
        np.testing.assert_array_equal(d["token"],a["token"])
        np.testing.assert_array_equal(d["token"],banks[0][2][offset:offset+len(a["token"])])
        pos=sr.centers(d)
        for j in range(len(a["token"])):
            ids,x=sr.packet(d,pos,j)
            where=a["window"]==j
            np.testing.assert_array_equal(a["det_id"][where],ids)
            np.testing.assert_allclose(a["features"][where],x,rtol=2.e-6,atol=1.e-5)
            rows.extend(features_for_actor(x[k],banks,j+offset,d,i) for k,i in enumerate(ids))
        a["window"]=a["window"]+offset
        data.append(a)
    obs={k:np.concatenate([p[k] for p in data]) for k in data[0]}
    x=np.array(rows)
    assert x.shape==(len(obs["window"]),168) and np.isfinite(x).all()
    return obs,x


def supervision(obs):
    roster=read(LABELS/"roster.json")
    fit=[r for r in roster["samples"] if r["split"]=="fit"]
    groups=read(SOC/"actors.json")["groups"]
    fold={d:i for i,g in enumerate(groups) for d in g}
    assert len(fold)==sum(map(len,groups))==13 and set(fold)==set(roster["split"]["fit"])
    drive={r["token"]:r["drive"] for r in fit}
    drives=np.array([drive.get(t,"") for t in obs["token"]])[obs["window"]]
    group=np.array([fold.get(d,-1) for d in drives])
    assert sha(SOC/"truth.npz")==read(SOC/"truth.json")["data"]
    truth=checked(SOC/"truth.npz")
    det=checked(SOC/"detect.npz")
    index={t:i for i,t in enumerate(det["token"])}
    lookup={(t,u):i for i,(t,u) in enumerate(zip(truth["token"],truth["track"],strict=True))}
    y=np.full(len(group),-1,int)
    target=y.copy()
    for row in fit:
        t=row["token"]
        frame=log_frames(row["file"])[row["i"]]
        assert frame["token"]==t
        ann=frame["anns"]
        rows=np.flatnonzero(obs["window"]==index[t])
        state={}
        for name,idx,box,v in zip(ann["gt_names"],ann["track_tokens"],ann["gt_boxes"],ann["gt_velocity_3d"],strict=True):
            speed=np.linalg.norm(v[:2])
            if name=="vehicle" and np.linalg.norm(box[:2])<=40 and np.isfinite(speed) and (speed<=.3 or speed>=1.):
                state[str(idx)]=int(speed>=1.)
        for j,u in matches(frame,det,obs["det_id"][rows]):
            y[rows[j]]=state.get(u,-1)
            target[rows[j]]=lookup.get((t,u),-1)
    assert np.all(y[group<0]==-1) and np.all(target[group<0]==-1)
    return group,drives,y,target,truth


def classify(x,y,train):
    take=train&(y>=0)
    assert set(y[take])=={0,1}
    models=[]
    for seed in SEEDS:
        m=ExtraTreesClassifier(n_estimators=120,min_samples_leaf=6,max_features="sqrt",
            class_weight="balanced",random_state=seed,n_jobs=2)
        m.fit(x[take],y[take])
        m.n_jobs=1
        models.append(m)
    return models


def probability(models,x):
    return np.mean([m.predict_proba(x)[:,1] for m in models],0)


def nested(x,group,drives,y,target,truth,obs,mode):
    # Each distinct training set predicts only groups excluded from that set.
    cache={}
    def estimate(train):
        key=tuple(np.unique(group[train]).tolist())
        if key not in cache:
            assert np.array_equal(np.isin(group,key),train)
            models=classify(x,y,train)
            score=np.full(len(group),np.nan)
            score[~train]=probability(models,x[~train])
            cache[key]=score
        return cache[key]
    states={k:np.full_like(obs[k],np.nan) for k in ("tracks","sigma","mobility")}
    p=np.full(len(group),np.nan)
    for outer,fit,test,inner in folds(group):
        assert not set(drives[fit])&set(drives[test])
        trial=estimate(fit).copy()
        for train,val in inner:
            assert not (test & (train|val)).any() and not (train&val).any()
            trial[val]=estimate(train)[val]
        assert np.isfinite(trial).all()
        p[test]=trial[test]
        inputs=np.column_stack([x[:,:40],trial])
        models=sm.fit(inputs,drives,fit,target,truth)
        # Freeze location and extent at their common cross-fitted values.
        tracks,_,sigma,mobility=sm.predict(inputs[test],models)
        states["tracks"][test]=obs["tracks"][test,:1]+(tracks-tracks[:,:1])
        states["sigma"][test]=sigma
        states["mobility"][test]=mobility
        if outer==-1:
            path=OUT/(mode+"_future.pkl")
            path.write_bytes(pickle.dumps((classify(x,y,fit),models),protocol=5))
            check,forecaster=pickle.loads(path.read_bytes())
            np.testing.assert_allclose(probability(check,x[test]),p[test],atol=1.e-12,rtol=0)
            np.testing.assert_array_equal(sm.predict(inputs[test],forecaster)[0],tracks)
        print(mode,outer,int(test.sum()),flush=True)
    assert all(np.isfinite(v).all() for v in states.values())
    return dict(score=p,**states)


def cache_grid(obs,mode,states,ctrl):
    d=sc.dense({**obs,**states},ctrl["token"])
    chunks=[]
    for j in range(0,len(ctrl["token"]),32):
        sl=slice(j,j+32)
        chunks.append(sc.rollout({k:v[sl] for k,v in d.items()},"learned",ctrl["first"][sl],ctrl["second"][sl])[:2])
    first,tail=[np.concatenate(b) for b in zip(*chunks,strict=True)]
    assert np.isfinite(first).all() and np.isfinite(tail).all()
    np.savez_compressed(OUT/(mode+"_grid.npz"),token=ctrl["token"],first=first,tail=tail)
    print(mode,"features",first.shape,tail.shape,flush=True)


def main():
    if (OUT/"locked.json").exists():
        raise FileExistsError("Locked trial")
    obs,x=observed()
    group,drives,y,target,truth=supervision(obs)
    print("training labels",int((y>=0).sum()),int((target>=0).sum()),flush=True)
    arrays={k:obs[k] for k in ("token","window","slot","det_id","features","size")}
    arrays["fold"]=group
    controls=[]
    for folder in (SOC,SOC/"panel"):
        assert read(folder/"control.json")["data"]==sha(folder/"control.npz")
        controls.append(checked(folder/"control.npz"))
    ctrl={k:np.concatenate([c[k] for c in controls]) for k in ("token","first","second")}
    assert set(ctrl["token"])==set(obs["token"]) and len(set(ctrl["token"]))==2151
    for mode in ("motion","history","tracks","static"):
        if mode in ("motion","history"):
            s=nested(x if mode=="motion" else x[:,:40],group,drives,y,target,truth,obs,mode)
        elif mode=="tracks":
            s={k:obs[k] for k in ("tracks","sigma","mobility")}
        else:
            s=dict(tracks=np.repeat(obs["tracks"][:,:1],17,axis=1),sigma=np.zeros_like(obs["sigma"]),
                   mobility=np.zeros_like(obs["mobility"]))
        if mode=="motion":
            assert read(PREV/"vehicle_scores.json")["data"]==sha(PREV/"vehicle_scores.npz")
            v=checked(PREV/"vehicle_scores.npz")
            ids={(i,j):k for k,(i,j) in enumerate(zip(obs["window"],obs["det_id"],strict=True))}
            assert len(ids)==len(group)
            keep=np.array([ids[i,j] for i,j in zip(v["window"],v["det_id"],strict=True)])
            assert (group[keep]<0).all()
            np.testing.assert_allclose(s["score"][keep],v["wa_score"],rtol=0,atol=1.e-12)
            print("WA verified",len(keep),flush=True)
        arrays.update({mode+"_"+k:v for k,v in s.items()})
        cache_grid(obs,mode,s,ctrl)
    np.savez_compressed(OUT/"observed.npz",**arrays)
    paths=["observed.npz","history_future.pkl","motion_future.pkl","PROTOCOL.md",
           *[m+"_grid.npz" for m in MODES],"../../../examples/wa_jepa_fusion/peer70_forecast.py",
           "../../../examples/wa_jepa_fusion/separate70_vehicles.py","../../../examples/wa_jepa_fusion/social70_motion.py",
           "../../../qinmeng_worldmodel/social_clearance.py","../../../qinmeng_worldmodel/social_rollout.py",
           "../value70-v3/roster.json","../separate70-v1/vehicle_scores.npz",
           *["../social70-v2/"+tag+name+".npz" for tag in ("","panel/") for name in ("actors","detect","control")],
           "../social70-v2/truth.npz","../social70-v2/actors.json"]
    write(OUT/"forecast.json",dict(refs={f:sha(OUT/f) for f in paths},verified=len(keep),actors=len(group),
          labels=int((y>=0).sum()),trajectories=int((target>=0).sum()),groups=read(SOC/"actors.json")["groups"]))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
