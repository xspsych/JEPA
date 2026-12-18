"""Offline vehicle probe using only image detections for features, with coverage relative to GT."""
from pathlib import Path
import pickle
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
from separate70_train import LAB,OUT,sha,read,write,log_frames,LABELS,checked,enc
from social70_motion import matches,sr,CAMS
from query70_data import digest

SOC=LAB/"social70-v2"
SEEDS=(1717,1718,1719)
WA_COLUMNS=np.r_[0:104,168:232]
CURRENT=[0,1,6,7,8,9,*range(11,17),*range(21,29),35,38,39]


def roi(tokens,box,shift=0):
    """Area weights for the observed current detection at the same pixels across the two slots."""
    x0,y0,x1,y1=np.asarray(box)*[32,16,32,16]
    u=np.arange(max(0,int(np.floor(x0))),min(32,int(np.ceil(x1))))
    v=np.arange(max(0,int(np.floor(y0))),min(16,int(np.ceil(y1))))
    wx=np.maximum(0,np.minimum(u+1,x1)-np.maximum(u,x0))
    wy=np.maximum(0,np.minimum(v+1,y1)-np.maximum(v,y0))
    weights=wy[:,None]*wx[None,:]
    if weights.sum()<=0:
        raise ValueError("Empty detection")
    return np.einsum("tijc,ij->tc",tokens[:,v[:,None],(u+shift)%32,:],weights/weights.sum())


def features_for_actor(history,banks,window,det,i,shift=0):
    patches=[roi(data[window,det["cam"][i]],det["box"][i],shift)*scale for data,scale,_ in banks]
    a,b=np.concatenate(patches,axis=1)
    return np.concatenate([history,.5*(a+b),b-a])


def bank(path):
    meta=read(path/"context.json")
    assert digest(meta["path"])==meta["data"] and sha(path/"context.npz")==meta["meta"]
    stats=checked(path/"context.npz")
    return np.load(meta["path"],mmap_mode="r"),stats["scale"]/stats["std"],stats["token"]


def raw_observations():
    meta=read(SOC/"detect.json")
    assert meta["data"]==sha(SOC/"detect.npz") and list(CAMS)==meta["cameras"]
    det=checked(SOC/"detect.npz")
    pos=sr.centers(det)
    banks=[bank(f) for f in (enc.B,enc.OUT)]
    for _,_,tokens in banks:
        assert list(tokens[:len(det["token"])])==list(det["token"])
    features,labels,counts,shifted=[],[],Counter(),[]
    mapping={t:i for i,t in enumerate(det["token"])}
    for row in read(LABELS/"roster.json")["samples"]:
        frame=log_frames(row["file"])[row["i"]]
        assert frame["token"]==row["token"]
        j=mapping[row["token"]]
        ids,x=sr.packet(det,pos,j)
        ann=frame["anns"]
        truth={}
        for name,idx,box,v in zip(ann["gt_names"],ann["track_tokens"],ann["gt_boxes"],ann["gt_velocity_3d"],strict=True):
            speed=np.linalg.norm(v[:2])
            dist=np.linalg.norm(box[:2])
            if name!="vehicle" or not np.isfinite(speed+dist) or dist>40 or .3<speed<1.:
                continue
            state=int(speed>=1.)
            truth[str(idx)]=(dist,state)
            counts[row["split"],"near" if dist<20 else "far",state]+=1
        for q,idx in matches(frame,det,ids):
            if idx not in truth:
                continue
            dist,state=truth[idx]
            i=ids[q]
            features.append(features_for_actor(x[q],banks,j,det,i))
            if row["split"]=="test":
                shifted.append(features_for_actor(x[q],banks,j,det,i,16))
            labels.append((row["split"],row["drive"],dist,state,idx,i))
    cols=list(zip(*labels,strict=True))
    split,drive,dist,y,idx,det_id=[np.asarray(v) for v in cols]
    return np.asarray(features),split,drive,dist,y,idx,counts,np.asarray(shifted),det_id


def metrics(y,p,cut):
    hit=p>=cut
    good=y==1
    tp=int((hit&good).sum())
    tn=int((~hit&~good).sum())
    if good.any() and (~good).any():
        auc=float(roc_auc_score(y,p))
        ap=float(average_precision_score(y,p))
    else:
        auc=ap=None
    return dict(n=len(y),moving=int(good.sum()),stopped=int((~good).sum()),auc=auc,ap=ap,
                detected_moving=tp,detected_stopped=tn,fp=int((hit&~good).sum()),fn=int((~hit&good).sum()),
                tpr=tp/int(good.sum()) if good.any() else None,
                tnr=tn/int((~good).sum()) if (~good).any() else None,
                precision=tp/int(hit.sum()) if hit.any() else None)


def main():
    assert all(sha(OUT/n)==v for n,v in read(OUT/"signatures.json").items())
    x,split,drive,dist,y,track,counts,shifted,det_id=raw_observations()
    assert x.shape[1]==296 and np.isfinite(x).all()
    fit,cal,test=(split==s for s in ("fit","cal","test"))
    assert not set(drive[fit])&set(drive[test]) and not set(drive[cal])&set(drive[test])
    assert not set(track[fit])&set(track[test])
    context,delta=x[:,40:168],x[:,168:]
    geometry=x[:,CURRENT]
    history=x[:,:40]
    arms=dict(geometry=geometry,history=history,local_stable=np.c_[geometry,context],
              local_change=np.c_[geometry,delta],local_both=np.c_[geometry,context,delta],
              history_wa=x[:,WA_COLUMNS],
              history_dino=np.c_[history,context[:,64:],delta[:,64:]],
              history_plus_local=x)
    subsets={"all":test,"near":test&(dist<20.),"far":test&(dist>=20.),"linked":test&(x[:,4]>=2),
             "singleton":test&(x[:,4]<2)}
    subsets.update({v:test&(drive==v) for v in sorted(set(drive[test]))})
    coverage={}
    for part in ("all","near","far"):
        mask=subsets[part]
        coverage[part]={}
        for j,key in enumerate(("stopped","moving")):
            total=sum(n for (s,r,c),n in counts.items() if s=="test" and (part=="all" or part==r) and c==j)
            matched=mask&(y==j)
            coverage[part][key]=dict(total=total,matched=int(matched.sum()),unique=len(set(track[matched])),
                coverage=float(matched.sum()/total),linked=int((matched&(x[:,4]>=2)).sum()))
    print("coverage",coverage["all"],flush=True)
    assert [coverage["all"][k]["total"] for k in ("moving","stopped")]==read(OUT/"motion.json")["counts"]["test"]["observations"]
    report={}
    switched=np.zeros(len(y),bool)
    for track_id in np.unique(track[test]):
        rows=test&(track==track_id)
        if len(np.unique(y[rows]))==2:
            switched|=rows
    subsets["both_states"]=switched
    for name,v in arms.items():
        predictions=[]
        models=[]
        for seed in SEEDS:
            model=ExtraTreesClassifier(n_estimators=120,min_samples_leaf=6,max_features="sqrt",
                      class_weight="balanced",random_state=seed,n_jobs=2)
            model.fit(v[fit],y[fit])
            predictions.append(model.predict_proba(v)[:,1])
            model.n_jobs=1
            models.append(model)
        p=np.mean(predictions,axis=0)
        f,t,c=roc_curve(y[cal],p[cal])
        cut=float(c[1+np.argmax((t-f)[1:])])
        result={k:metrics(y[m],p[m],cut) for k,m in subsets.items()}
        report[name]=dict(cut=cut,cal=metrics(y[cal],p[cal],cut),test=result)
        if name=="history_wa":
            (OUT/"vehicle_wa.pkl").write_bytes(pickle.dumps((models,cut),protocol=5))
            wa_scores=p[test]
            ctrl=np.mean([m.predict_proba(shifted[:,WA_COLUMNS])[:,1] for m in models],axis=0)
            report["shifted_wa"]=dict(cut=cut,test={k:metrics(y[m],ctrl[m[test]],cut) for k,m in subsets.items()})
        if name=="history_plus_local":
            shifted_scores=np.mean([m.predict_proba(shifted)[:,1] for m in models],axis=0)
            report["shifted"]=dict(cut=cut,test={k:metrics(y[m],shifted_scores[m[test]],cut) for k,m in subsets.items()})
            (OUT/"vehicle_model.pkl").write_bytes(pickle.dumps((models,cut),protocol=5))
            np.savez_compressed(OUT/"vehicle_check.npz",det_id=det_id[test],score=p[test],target=y[test],
                                distance=dist[test],drive=drive[test],track=track[test],wa_score=wa_scores)
        print(name,result["all"],flush=True)
    write(OUT/"vehicles.json",dict(source=sha(Path(__file__)),signature=sha(OUT/"signatures.json"),
        sources={k:sha(s) for k,s in (("detections",SOC/"detect.json"),("wa",enc.B/"context.json"),
                         ("dino",enc.OUT/"context.json"),("roster",LABELS/"roster.json"),
                         ("motion",Path(__file__).with_name("social70_motion.py")),("rollout",Path(sr.__file__)))},
        coverage=coverage,arms=report,seeds=SEEDS,model=sha(OUT/"vehicle_model.pkl"),check=sha(OUT/"vehicle_check.npz"),
        wa=sha(OUT/"vehicle_wa.pkl"),tracks_both_states=len(set(track[switched])),
        size={k:int((split==k).sum()) for k in ("fit","cal","test")}))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
