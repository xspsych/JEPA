"""Fit vehicle motion from linked image detections. Truth never determines inference eligibility."""
from pathlib import Path
import pickle
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from value70_train import LAB,read,write,sha,log_frames
from qinmeng_worldmodel import social_rollout as sr

OUT=LAB/"social70-v2"
V3=LAB/"value70-v3"
H=LAB/"horizon70-v1"
CAMS=("CAM_L0","CAM_F0","CAM_R0","CAM_B0")
CORNERS=.5*np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])


def observations(det):
    pos=sr.centers(det)
    feats=[]
    index=[]
    for j in range(len(det["token"])):
        ids,x=sr.packet(det,pos,j)
        feats.append(x)
        index.extend((j,k,i) for k,i in enumerate(ids))
    n,k,idx=np.array(index,int).T
    features=np.concatenate(feats)
    assert np.isfinite(features).all()
    return n,k,idx,features


def matches(frame,d,ids):
    """For offline supervision only. Project current annotated vehicle volumes to the camera."""
    ann=frame["anns"]
    loc=np.where(np.array(ann["gt_names"])=="vehicle")[0]
    if not len(loc) or not len(ids):
        return []
    b=np.asarray(ann["gt_boxes"])[loc]
    xyz=b[:,None,3:6]*CORNERS
    c,s=np.cos(b[:,6,None]),np.sin(b[:,6,None])
    x,y=xyz[...,0].copy(),xyz[...,1].copy()
    xyz[...,0],xyz[...,1]=c*x-s*y,s*x+c*y
    xyz+=b[:,None,:3]
    iou=np.zeros((len(ids),len(loc)))
    for v,name in enumerate(CAMS):
        sub=np.where(d["cam"][ids]==v)[0]
        if not len(sub):
            continue
        m=frame["cams"][name]
        q=(xyz-m["sensor2lidar_translation"])@np.linalg.inv(m["sensor2lidar_rotation"]).T
        uv=q@m["cam_intrinsic"].T
        screen=(uv[...,:2]/uv[...,2:].clip(.1)/np.array([1920.,1080.])).clip(0.,1.)
        a=screen.min(1)
        h=screen.max(1)
        pred=d["box"][ids[sub],None]
        left,right=pred[...,:2],pred[...,2:]
        area=np.prod((np.minimum(right,h)-np.maximum(left,a)).clip(0.),axis=-1)
        union=np.prod(right-left,axis=-1)+np.prod(h-a,axis=-1)-area
        iou[sub]=area/union.clip(1.e-8)*(q[...,2].min(1)>.15)
    i,j=linear_sum_assignment(-np.where(iou>=.25,1.+iou,0.))
    return [(int(u),str(ann["track_tokens"][loc[v]])) for u,v in zip(i,j,strict=True) if iou[u,v]>=.25]


def labels(roster,d,n,idx,truth):
    mapping={(t,g):j for j,(t,g) in enumerate(zip(truth["token"],truth["track"],strict=True))}
    indices={t:j for j,t in enumerate(d["token"])}
    match=np.full(len(idx),-1,int)
    for r in roster:
        t=r["token"]
        i=indices[t]
        wh=np.flatnonzero(n==i)
        if len(wh):
            frame=log_frames(r["file"])[r["i"]]
            assert frame["token"]==t
            for local,track in matches(frame,d,idx[wh]):
                match[wh[local]]=mapping.get((t,track),-1)
    return match


def fit(x,drive,eligible,match,truth):
    picked=np.flatnonzero(eligible & (match>=0))
    y=match[picked]
    box=truth["boxes"][y]
    now=box[:,3]
    models=[]
    for j,t in enumerate((0,*sr.HORIZONS)):
        last=3+2*t
        ok=truth["valid"][y,last]
        if t==0:
            correction=np.clip(now[:,:2]-x[picked,:2],-8.,8.)
            target=np.column_stack([correction,now[:,3:5]])
        else:
            dt=truth["dt"][y,last,None]
            delta=(box[:,last,:2]-now[:,:2])/dt
            speed2=(delta**2).sum(1).clip(0.,900.)
            target=np.column_stack([delta.clip(-30.,30.),speed2*.05,(speed2>=1.).astype(float)])
        assert ok.sum()>50
        g=drive[picked][ok]
        _,inv,count=np.unique(g,return_inverse=True,return_counts=True)
        model=ExtraTreesRegressor(n_estimators=48,max_features=.75,min_samples_leaf=6,
                                  max_depth=16,random_state=840+j,n_jobs=3)
        model.fit(x[picked][ok],target[ok],sample_weight=1./count[inv])
        model.n_jobs=1
        models.append(model)
    return models


def predict(x,models):
    values=np.stack([m.predict(x) for m in models],axis=1)
    origin=x[:,:2]+values[:,0,:2]
    size=values[:,0,2:].clip([1.,.6],[15.,3.])
    vel=values[:,1:,:2]
    sigma=np.sqrt((20.*values[:,1:,2]-(vel**2).sum(2)).clip(0.,100.))
    knots=origin[:,None]+vel*np.array(sr.HORIZONS)[None,:,None]
    tracks=np.zeros((len(x),17,2))
    tracks[:,0]=origin
    last=0
    for j,t in enumerate(sr.HORIZONS):
        for k in range(last+1,2*t+1):
            a=(k-last)/(2*t-last)
            tracks[:,k]=(1.-a)*tracks[:,last]+a*knots[:,j]
        last=2*t
    return tracks,size,sigma,values[:,1:,3]


def report(mask,match,truth,tracks,x,mobility):
    take=np.flatnonzero(mask & (match>=0))
    y=match[take]
    b=truth["boxes"][y,:,:2]
    prior=tracks[take,0]
    info=dict(detected=int(mask.sum()),matched=len(y),n_history=int((x[take,4]>=2).sum()),
              foot_error=float(np.linalg.norm(x[take,:2]-b[:,3],axis=1).mean()),
              origin_error=float(np.linalg.norm(prior-b[:,3],axis=1).mean()))
    # All three methods start from the same corrected center.
    for i,t in enumerate(sr.HORIZONS):
        j=3+2*t
        ok=truth["valid"][y,j]
        delta=b[:,j]-b[:,3]
        moving=np.linalg.norm(delta,axis=1)>=truth["dt"][y,j]
        err=tracks[take,2*t]-b[:,j]
        at=info[str(t)]={}
        for group,m in (("all",ok),("moving",ok&moving),("stopped",ok&~moving)):
            if m.any():
                mean=lambda v:float(np.linalg.norm(v[m],axis=1).mean())
                at[group]=dict(n=int(m.sum()),static=mean(prior-b[:,j]),
                    cv=mean(prior+t*x[take,2:4]-b[:,j]),learned=mean(err),
                    majority=mean(np.where(mobility[take,i,None]>=.5,err,prior-b[:,j])))
        at["brier"]=float(np.mean((mobility[take[ok],i]-moving[ok])**2))
        at["accuracy"]=float(((mobility[take[ok],i]>=.5)==moving[ok]).mean())
    return info


def main():
    start=time.monotonic()
    assert sha(OUT/"detect.npz")==read(OUT/"detect.json")["data"]
    assert sha(OUT/"truth.npz")==read(OUT/"truth.json")["data"]
    with np.load(OUT/"detect.npz",allow_pickle=False) as z:
        d=dict(z)
    with np.load(OUT/"truth.npz",allow_pickle=False) as z:
        truth=dict(z)
    roster=read(V3/"roster.json")
    records={r["token"]:r for r in roster["samples"]}
    train=set(records)
    all_ids=d["token"]
    with np.load(H/"context.npz") as origin:
        assert set(all_ids)==set(origin["token"]) and len(all_ids)==1857
    assert set(truth["token"])<=train
    n,k,idx,x=observations(d)
    split=np.array([records.get(t,{}).get("split","eval") for t in all_ids])
    drive=np.array([records.get(t,{}).get("drive","") for t in all_ids])[n]
    matched=labels(roster["samples"],d,n,idx,truth)
    assert np.all(matched[split[n]=="eval"]==-1)
    anchors=split[n]=="fit"
    groups=[g.tolist() for g in np.array_split(sorted(roster["split"]["fit"]),4)]
    assert set(drive[anchors])==set(roster["split"]["fit"])
    tracks=np.zeros((len(x),17,2))
    size=np.zeros((len(x),2))
    sigma=np.zeros((len(x),4))
    mobility=np.zeros_like(sigma)
    count=np.zeros(len(x),int)
    print("matched",int((matched>=0).sum()),"of",len(x),"seconds",time.monotonic()-start,flush=True)
    for folded in groups+[None]:
        check=np.isin(drive,folded) if folded is not None else ~anchors
        train_mask=anchors&~check
        assert not set(drive[train_mask])&set(drive[check])
        models=fit(x,drive,train_mask,matched,truth)
        if folded is None:
            path=OUT/"motion.pkl"
            path.write_bytes(pickle.dumps(models,protocol=5))
            models=pickle.loads(path.read_bytes())
        tracks[check],size[check],sigma[check],mobility[check]=predict(x[check],models)
        count[check]+=1
        print("fold",int(check.sum()),round(time.monotonic()-start,2),flush=True)
    assert (count==1).all()
    arr=dict(token=all_ids,window=n,slot=k,det_id=idx,features=x,tracks=tracks,size=size,
             sigma=sigma,mobility=mobility)
    for key,val in arr.items():
        if val.dtype.kind=="f":
            assert np.isfinite(val).all()
            arr[key]=val.astype(np.float32)
    np.savez_compressed(OUT/"actors.npz",**arr)
    metrics={s:report(split[n]==s,matched,truth,tracks,x,mobility) for s in ("fit","cal","test")}
    for s in ("fit","cal","test","eval"):
        m=split[n]==s
        metrics.setdefault(s,{}).update(windows=int((split==s).sum()),nonempty=int(len(set(n[m]))),
             observations=int(m.sum()),linked=int((x[m,4]>=2).sum()),four=int((x[m,4]==4).sum()))
    meta=dict(groups=groups,metrics=metrics,model=sha(path),data=sha(OUT/"actors.npz"),
        source=sha(Path(__file__)),module=sha(Path(sr.__file__)),detector=sha(OUT/"detect.json"),
        truth=sha(OUT/"truth.json"),roster=sha(V3/"roster.json"),seconds=time.monotonic()-start)
    write(OUT/"actors.json",meta)
    print(metrics["test"],metrics["eval"])


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
