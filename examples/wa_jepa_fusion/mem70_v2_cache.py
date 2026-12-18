"""Train pair scores on fit-only image projections with out-of-drive predictions."""
import time
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from mem70_cache import OUT as V1,LAB,sm,MARGIN,get_rows,poses,load,read,sha
from qinmeng_worldmodel import track_assignment as ta
from roadmargin_issue import save
import os
OUT=LAB/"mem70-v2"
A=V1/"association"


def forests(x,table,time,fit):
    # Indices for all non-fitting windows remain unknown, including every diagnostic window.
    i,a,j,b,k=table.T
    valid=np.isin(i,fit)
    i,a,j,b,k=[v[valid] for v in (i,a,j,b,k)]
    with load(A/"labels.npz") as z:
        np.testing.assert_array_equal(z["token"],get_rows()[0])
        ident=z["ident"][fit]
        xy=z["xy"][fit]
    key=np.full(len(time),-1,dtype=int)
    key[fit]=np.arange(len(fit))
    local=key[i]
    assert (local>=0).all()
    p,q=ident[local,a,j],ident[local,b,k]
    known=(p>=0)&(q>=0)
    same=known&(p==q)
    dt=time[i,b]-time[i,a]
    velocity=(xy[local,b,k]-xy[local,a,j])/dt[:,None]
    assert np.isfinite(velocity[same]).all()
    features=x[valid]
    model=ExtraTreesClassifier(n_estimators=96,max_features=.48,min_samples_leaf=4,max_depth=18,
                                n_jobs=4,random_state=921)
    model.fit(features[known],same[known])
    motion=ExtraTreesRegressor(n_estimators=64,max_features=.52,min_samples_leaf=6,max_depth=16,
                               n_jobs=4,random_state=922)
    motion.fit(features[same],velocity[same].clip(-25.,25.))
    return model,motion,int(same.sum()),int(known.sum())


def transfer(epochs,data,clocks,origin):
    t=time.monotonic()
    idx,x=ta.pair_table(data,clocks,epochs["color"],epochs["edge"],origin)
    tokens,split,drive=get_rows()
    fit=np.flatnonzero(split=="fit")
    held=np.setdiff1d(np.arange(len(data)),fit)
    jobs=[]
    logs=np.unique(drive[fit])
    for j in range(4):
        val=fit[np.isin(drive[fit],logs[j::4])]
        jobs.append((np.setdiff1d(fit,val),val))
    jobs.append((fit,held))
    raw=np.zeros((len(idx),3),np.float32)
    coverage=np.zeros(len(data),int)
    folds=[]
    for tr,te in jobs:
        assert set(drive[tr]).isdisjoint(drive[te[te<len(tokens)]])
        model,motion,positives,known=forests(x,idx,clocks,tr)
        use=np.flatnonzero(np.isin(idx[:,0],te))
        coverage[te]+=1
        raw[use,0]=model.predict_proba(x[use])[:,1]
        raw[use,1:]=motion.predict(x[use])
        folds.append(dict(train_drives=np.unique(drive[tr]).tolist(),fit=len(tr),apply=len(te),
                          positive=positives,known=known,proposals=len(use)))
        print(len(folds),len(tr),len(te),positives,known,round(time.monotonic()-t,2),flush=True)
    np.testing.assert_array_equal(coverage,np.ones_like(coverage))
    joblib.dump((model,motion),OUT/"association.joblib",compress=1)
    # Direction is always older -> newer. Frame t receives no information from t+1.
    result=np.zeros((len(data),4,16,4,16,3),np.float32)
    result[tuple(idx.T)]=raw
    return result,folds


def main():
    if (OUT/"cache.json").exists():
        raise FileExistsError("Locked memory")
    with load(V1/"objects.npz") as z,load(A/"appearance.npz") as f,load(V1/"cache.npz") as prior:
        pack={k:prior[k] for k in prior.files}
        token=pack["token"]
        np.testing.assert_array_equal(token,f["token"])
        np.testing.assert_array_equal(token,z["token"])
        det,clocks=z["objects"],z["time"]
        with load(LAB/"suff70-v1/history.npz") as train,load(V1/"panel.npz") as ev:
            np.testing.assert_array_equal(token,np.concatenate([train["token"],ev["token"]]))
            ego=np.concatenate([train["ego"],ev["ego"]])
        predicted,folds=transfer(f,det,clocks,ego)
    new=[ta.scan(d,t,p,e[:,4:6]) for d,t,p,e in zip(det,clocks,predicted,ego,strict=True)]
    tracks,chains=[np.stack(rows) for rows in zip(*new)]
    np.testing.assert_array_equal(tracks[:,:,sm.HITS],(chains>=0).sum(2))
    corners=poses(token,1149)
    pack["dynamic"]=np.concatenate([sm.query(tracks[i:i+64],corners[i:i+64]) for i in range(0,len(token),64)])
    pack["tracks"]=tracks.astype(np.float32)
    pack["chains"]=chains.astype(np.int16)
    assert np.isfinite(pack["dynamic"]).all()
    target=OUT/"cache.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream,**pack)
    paths=[Path(__file__),Path(ta.__file__),Path(sm.__file__),OUT/"PROTOCOL.md",V1/"cache.json",V1/"objects.json",
        A/"labels.json",A/"appearance.json",MARGIN/"eval_poses.json",MARGIN/"poses.json",OUT/"association.joblib",
        Path(__file__).with_name("mem70_v2.py")]
    meta=dict(source=sha(Path(__file__)),data=sha(target),folds=folds,
              refs={Path(os.path.relpath(f,OUT)).as_posix():sha(f) for f in paths},
              total_slots=int(tracks[:,:,9].sum()),links=int((tracks[:,:,sm.HITS]>1).sum()),
              rows=len(token),changed=["tracks","dynamic","chains"])
    save(OUT/"cache.json",meta)
    print(meta["total_slots"],meta["links"])


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
