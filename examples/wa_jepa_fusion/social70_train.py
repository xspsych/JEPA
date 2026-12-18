"""Train four paired return models on the same frozen WA and two-rate hidden state."""
from pathlib import Path
import pickle
import time
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from horizon70_train import (hr,tv,V3,read,write,sha,OUT as H,load_train,restore,inputs,contexts,weights)
from value70_train import score
from social70_features import OUT,sc,sr,load

ARMS=(*sc.MODES,"present","brake","guard")
SEED=1717


def files():
    names=["PROTOCOL.md","clearance.npz","clearance.json","actors.json","actors.npz",
           "detect.npz","detect.json","control.npz","control.json","tail.npz","tail.json",
           "../horizon70-v1/locked.json","../horizon70-v1/horizon.npz","../horizon70-v1/context.json",
           "../horizon70-v1/context.npz","../value70-v3/labels.json","../value70-v3/roster.json"]
    names.extend("../../../qinmeng_worldmodel/"+s+".py" for s in
        ("social_rollout","social_clearance","trajectory_value","hierarchical_return","recovery_actions"))
    names.extend("../../../examples/wa_jepa_fusion/social70_"+s+".py" for s in
        ("features","control","motion","detect","tail","train","labels"))
    return {s:sha(OUT/s) for s in names}


def layers():
    meta=read(H/"locked.json")
    assert sha(H/"horizon.npz")==meta["model"] and sha(Path(hr.__file__))==meta["module"]
    assert sha(H/"context.json")==meta["contexts"]
    nets,params=restore(H/"horizon.npz",meta["stats"])
    grid=load("clearance")
    ctrl=load("control")
    info=read(OUT/"clearance.json")
    assert all(sha(OUT/file)==info[key] for file,key in
               (("actors.json","motion"),("control.json","control"),(Path(sc.__file__),"module"),(Path(sr.__file__),"rollout")))
    assert list(grid["token"])==list(ctrl["token"])
    return contexts(),nets["memory"],params,grid,ctrl


@torch.inference_mode()
def common(d,resources):
    pool,nets,stats,grid,ctrl=resources
    mapping={t:i for i,t in enumerate(grid["token"])}
    i=np.array([mapping[t] for t in d["token"]])
    x,_=inputs(d,pool,stats)
    n=len(i)
    z=[]
    for net in nets:
        s=net.start(x["shared"],x["memory"])[:,None].expand(n,25,48)
        end=net.rollout(s.reshape(n*25,48),x["commands"].reshape(n*25,8,3))[0].reshape(n,25,48)
        z.append(end.numpy())
    # Estimate each physical continuation, without conditioning on a realized future frame.
    first=ctrl["first"][i]
    second=ctrl["second"][i]
    np.testing.assert_allclose(first[:,:,-1],d["camera"][:,:,11:14],rtol=0.,atol=1.e-4)
    rel=second[...,-1,:]-first[:,:,-1,None,:]
    angle=first[:,:,-1,None,2]
    c,s=np.cos(angle),np.sin(angle)
    delta=second[...,1:,:2]-second[...,:-1,:2]
    motion=np.stack([rel[...,0]*c+rel[...,1]*s,-rel[...,0]*s+rel[...,1]*c,np.sin(rel[...,2]),
                     np.linalg.norm(delta,axis=-1).sum(-1)],axis=-1)
    state=tv.descriptors(d["paths"],d["camera"],d["history"])
    current=np.concatenate([state,*z],axis=2).astype(np.float32)
    return current,motion.reshape(n,25,-1),i


def design(features,grid,mode):
    current,physical,i=features
    if mode=="blind":
        return current,np.concatenate([current,physical],2),None
    short,long=grid[mode+"_first"][i],grid[mode+"_tail"][i]
    x=np.concatenate([current,short,short-short[:,:1]],axis=2)
    y=np.concatenate([x,physical,long.reshape(len(x),25,-1)],axis=2)
    return x,y,short


def targets(d):
    # No fabricated continuations on windows lacking an observed second-stage WA action.
    tails=np.full((len(d["token"]),25,6),np.nan)
    for j in np.flatnonzero(d["present"]):
        with np.load(V3/"training"/(d["token"][j]+".npz")) as z:
            assert z["valid_next"]
            tails[j]=score(z["tail"],False)
    q=d["q"][...,0]
    ok=d["present"]
    np.testing.assert_allclose(tails[ok].max(2)*q[ok],d["q"][ok,:,2])
    return tails


def fit(d,views,tails):
    x,y,_=views
    q=d["q"][...,0]
    fail=(d["hard"]<d["hard"][:,:1]-1.e-10).astype(float)
    safe=(d["hard"].min(2)>=1.-1.e-10).astype(float)
    z=np.concatenate([q[...,None],fail,safe[...,None]],2)
    base=weights(d["drive"])
    def forest(features,values,w,seed,leaf):
        model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=leaf,max_features=.22,
                                max_depth=16,n_jobs=2,random_state=seed)
        model.fit(features,values,sample_weight=w)
        model.n_jobs=1
        return model
    now=forest(x.reshape(-1,x.shape[-1]),z.reshape(-1,6),np.repeat(base,25),SEED,12)
    ok=d["present"]
    # Estimate the first-return-weighted continuation. Each drive has equal total mass.
    w=weights(d["drive"][ok])[:,None]*q[ok]
    valid=w>0
    tail=forest(y[ok][valid],tails[ok][valid],w[valid],SEED+1,12)
    return now,tail


def predict(models,views):
    x,y,_=views
    a,b=models
    values=a.predict(x.reshape(-1,x.shape[-1])).reshape(len(x),25,6)
    utility=b.predict(y.reshape(-1,y.shape[-1])).reshape(len(y),25,6)
    joint=values[:,:,:1]*utility
    assert np.isfinite(values).all() and np.isfinite(joint).all()
    assert (joint>=-1.e-9).all() and (joint<=values[:,:,:1]+1.e-9).all()
    return values.clip(0.,1.),joint.clip(0.,1.)


def propose(paths,values,joint,kind,short):
    if kind=="present":
        val=values[:,:,0]
    elif kind=="brake":
        val=joint[:,:,5]
    else:
        val=joint.max(2)
    dist=np.linalg.norm(paths[...,:2]-paths[:,:1,:,:2],axis=3)
    utility=val-val[:,:1]-.004*dist[:,:,-1]-.006*dist.mean(2)
    ok=values[:,:,1:5].max(2)<=.05
    if kind=="guard":
        ix=np.arange(len(paths))
        near=np.column_stack([sc.direct_conflict(short,np.full(len(ix),k,int)) for k in range(25)])
        ok &= near
    ok[:,0]=True
    action=np.where(ok,utility,-np.inf).argmax(1)
    return tv.Proposal(action,utility[np.arange(len(paths)),action],ok,utility)


def all_predictions(models,d,res):
    feats=common(d,res)
    pred={}
    options={}
    for mode in sc.MODES:
        views=design(feats,res[3],mode)
        a,b=predict(models[mode],views)
        pred[mode]=(a,b)
        for arm in ([mode] if mode!="reactive" else [mode,"present","brake","guard"]):
            options[arm]=propose(d["paths"],a,b,arm,views[2])
    return pred,options


def status(d,proposals,cut):
    out={}
    for key,p in proposals.items():
        k=p.select(cut[key])
        j=np.arange(len(k)),k
        reg=(d["hard"][j]<d["hard"][:,0]-1.e-10).any(1)
        gained=(d["hard"][j]>d["hard"][:,0]+1.e-10).any(1)
        out[key]=dict(changed=int((k>0).sum()),lost=int(reg.sum()),rescued=int((gained&~reg).sum()),
            current_delta=float(100*(d["q"][j][:,0]-d["q"][:,0,0]).mean()))
    return out


def heldout(d,pred,proposals,cut):
    ok=d["present"]
    returns=targets(d)[ok]*d["q"][ok,:,0,None]
    info=status(d,proposals,cut)
    for name in ARMS:
        mode=name if name in sc.MODES else "reactive"
        now,combined=pred[mode]
        val=combined[ok]
        ids=val.argmax(2)
        if name=="brake":
            ids.fill(5)
        selected=proposals[name].select(cut[name])[ok]
        realized=np.take_along_axis(returns,ids[...,None],2)[...,0]
        baseline=realized[:,0]
        new=realized[np.arange(len(realized)),selected]
        delta=baseline-returns[:,0,5]
        info[name].update(n=len(delta),current_mae=float(abs(now[...,0]-d["q"][:,:,0]).mean()),
            joint_mae=float(abs(returns-val).mean()),template_count=np.bincount(ids[:,0],minlength=6).tolist(),
            all_parents=float(100*realized.mean()),fixed_A=float(100*baseline.mean()),actual=float(100*new.mean()),
            changes=int((selected>0).sum()),first_delta=float(100*(new-baseline).mean()),
            beats_brake=int((delta>1.e-8).sum()),worse_brake=int((delta< -1.e-8).sum()),
            per_drive={s:float(100*delta[d["drive"][ok]==s].mean()) for s in sorted(set(d["drive"][ok]))})
    return dict(arms=info,nominal=float(100*returns[:,0,0].mean()),brake=float(100*returns[:,0,5].mean()),
                oracle=float(100*returns[:,0].max(1).mean()),full_brake=float(100*returns[:,:,5].mean()))


def main():
    torch.set_num_threads(3)
    tic=time.monotonic()
    hashes=files()
    resources=layers()
    data=load_train()
    d=data["fit"]
    feats=common(d,resources)
    tails=targets(d)
    models={}
    for mode in sc.MODES:
        models[mode]=fit(d,design(feats,resources[3],mode),tails)
        print("trained",mode,round(time.monotonic()-tic,1),flush=True)
    path=OUT/"models.pkl"
    path.write_bytes(pickle.dumps(models,protocol=5))
    models=pickle.loads(path.read_bytes())
    cal=data["cal"]
    _,options=all_predictions(models,cal,resources)
    cut={k:tv.calibrate(p,cal["hard"],cal["q"][:,:,0]) for k,p in options.items()}
    results=status(cal,options,cut)
    assert not any(v["lost"] for v in results.values())
    assert files()==hashes
    write(OUT/"locked.json",dict(refs=hashes,model=sha(path),thresholds=cut,calibration=results,seed=SEED))
    print("locked",cut,flush=True)
    test=data["test"]
    pred,options=all_predictions(models,test,resources)
    hold=heldout(test,pred,options,cut)
    write(OUT/"holdout.json",dict(**hold,lock=sha(OUT/"locked.json")))
    for name,row in hold["arms"].items():
        print(name,row["fixed_A"],row["template_count"],row["first_delta"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
