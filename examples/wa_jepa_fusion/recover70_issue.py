"""Freeze train-only calibration and issue nine-action planning decisions before scoring."""
import json,pickle
from pathlib import Path
import numpy as np
from peer_rank_paths import LAB,sha,read

DEST=LAB/"recover70-v2"
OLD=LAB/"target70-v1"
ACTIONS=[0,1,2,3,20,21,22,23,24]
NAMES=("now","fixed","replan")


def verified(name):
    meta=read(DEST/(name+".json"))
    file=DEST/(name+".npz")
    assert sha(file)==meta["sha"] and sha(DEST/"TRAIN.md")==meta["protocol"]
    assert meta["source"]==sha(Path(__file__).with_name("recover70_data.py"))
    assert meta["parent"]==sha(OLD/(name+".npz")) and meta["actions"]==sha(LAB.parents[1]/"qinmeng_worldmodel/recovery_actions.py")
    with np.load(file,allow_pickle=False) as z:
        data=dict(z)
    assert np.isfinite(data["x"]).all() and data["x"].shape[1:]==(25,162)
    return data


def fit(train):
    from sklearn.ensemble import ExtraTreesRegressor
    x,y=train["x"],train["y"]
    fit=train["fit"]
    drive=train["drive"]
    assert len(set(drive[fit]))==7 and len(set(drive[~fit]))==3 and set(drive[fit]).isdisjoint(drive[~fit])
    assert np.isfinite(y).all() and (y>=-1.e-10).all() and (y<=1.).all()
    assert (y[...,0]<=y[...,2]+1.e-10).all() and (y[...,2]<=y[...,1]+1.e-10).all()
    y=np.concatenate([y,(~train["safe"])[...,None]],axis=-1)
    models=[]
    for i,exclude in enumerate(np.unique(drive[fit])):
        used=fit&(drive!=exclude)
        model=ExtraTreesRegressor(n_estimators=64,max_features=.55,min_samples_leaf=12,random_state=801+i,n_jobs=2)
        model.fit(x[used].reshape(-1,x.shape[2]),y[used].reshape(-1,4))
        model.n_jobs=1
        models.append(model)
    return models


def predict(models,x):
    return np.stack([m.predict(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:2],4) for m in models])


def propose(pred,paths,head,anchor=0,actions=ACTIONS):
    if pred.ndim!=4 or pred.shape[1:]!=(*paths.shape[:2],4) or not np.isfinite(pred).all():
        raise ValueError("Invalid risk estimates")
    if paths.shape[1:]!=(25,8,3) or not np.isfinite(paths).all():
        raise ValueError("Invalid trajectories")
    allowed=actions if anchor in actions else actions+[anchor]
    moved=np.linalg.norm(paths[:,allowed,:,:2]-paths[:,anchor:anchor+1,:,:2],axis=3)
    price=.01*moved[:,:,-1]+.015*moved.mean(axis=2)
    # Require agreement on the sign of the near-term risk change across training drives.
    safe=(pred[:,:,allowed,3]<=pred[:,:,anchor:anchor+1,3]+1.e-12).all(axis=0)
    lower=(pred[:,:,anchor:anchor+1,head]-pred[:,:,allowed,head]).min(axis=0)-price
    lower=np.where(safe,lower,-np.inf)
    best=lower.argmax(axis=1)
    return np.asarray(allowed)[best],lower[np.arange(len(best)),best]


def gate(which,gain,threshold,anchor=0):
    return np.where(gain>threshold,which,anchor)


def audit(data,anchor,policy):
    i=np.arange(len(policy))
    possible=data["possible"].any(axis=-1)&data["safe"]
    y=data["y"][:,:,2]
    old=slice(None),anchor
    new=i,policy
    current_lost=data["safe"][old]&~data["safe"][new]
    lost=possible[old]&~possible[new]
    rescued=~possible[old]&possible[new]
    harm=current_lost|lost|(y[new]>y[old]+.03)
    return dict(changes=int((policy!=anchor).sum()),current_lost=int(current_lost.sum()),
                lost=int(lost.sum()),saved=int(rescued.sum()),worse=int(harm.sum()),
                loss_before=float(y[old].mean()),loss_after=float(y[new].mean())),harm


def calibrate(data,pred,actions=ACTIONS):
    report={}
    for j,name in enumerate(NAMES):
        k,gain=propose(pred,data["paths"],j,actions=actions)
        raw,harm=audit(data,0,gate(k,gain,.02))
        threshold=max(.02,float(gain[harm].max(initial=0.)))
        gated,_=audit(data,0,gate(k,gain,threshold))
        assert gated["worse"]==0
        changed=[]
        for a in (1,3,4,5,6,7,8,11):
            c,v=propose(pred,data["paths"],j,a,actions)
            changed.append(audit(data,a,gate(c,v,threshold,a))[0])
        report[name]=dict(threshold=threshold,raw=raw,gated=gated,distorted={
            key:float(np.mean([r[key] for r in changed])) if key.startswith("loss") else sum(r[key] for r in changed)
            for key in changed[0]})
    return report


def label_summary(data,mask):
    ok=data["safe"][mask]
    can=data["possible"][mask]
    fixed_failed=ok&~can[:,:,0]
    saved=fixed_failed&can.any(axis=2)
    return dict(windows=len(ok),first_valid=int(ok.sum()),fixed_failed=int(fixed_failed.sum()),
                restored=int(saved.sum()),unresolved=int((fixed_failed&~saved).sum()),
                losses=data["y"][mask].mean((0,1)).tolist())


def write(file,obj):
    (DEST/file).write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False),encoding="utf-8")


def issue():
    train=verified("training")
    print("training",flush=True)
    models=fit(train)
    hold=~train["fit"]
    val={k:v[hold] for k,v in train.items()}
    held=predict(models,val["x"])
    report=calibrate(val,held)
    report.update({"full_"+k:v for k,v in calibrate(val,held,list(range(25))).items()})
    for arm,item in report.items():
        print(arm,round(item["threshold"],4),item["gated"],item["distorted"],flush=True)
    write("calibration.json",dict(arms=report,train=label_summary(train,~hold),validation=label_summary(train,hold)))
    (DEST/"trees.pkl").write_bytes(pickle.dumps(models,protocol=5))
    observed=verified("observations")
    assert len(set(observed["token"]))==376 and set(observed["token"]).isdisjoint(train["token"])
    pred=predict(models,observed["x"])
    choices=[{} for _ in observed["token"]]
    for name in report:
        j=NAMES.index(name.removeprefix("full_"))
        actions=list(range(25)) if name.startswith("full_") else ACTIONS
        k,v=propose(pred,observed["paths"],j,actions=actions)
        for arm,threshold in ((name,report[name]["threshold"]),("direct_"+name,.02)):
            picked=gate(k,v,threshold)
            for idx,row in enumerate(choices):
                row[arm]=dict(action=int(picked[idx]),margin=float(v[idx]))
    rows={str(t):dict(panel=str(observed["panel"][i]),choices=choices[i],paths=observed["paths"][i].tolist())
          for i,t in enumerate(observed["token"])}
    files=["trees.pkl","calibration.json","bank.json","observations.json","training.json","POLICY.md"]
    write("issued.json",dict(source=sha(Path(__file__)),refs={f:sha(DEST/f) for f in files},
                             rows=rows,arms=list(choices[0])))
    for panel in ("hard","regular","shard"):
        print(panel,{a:sum(r["choices"][a]["action"]!=0 for r in rows.values() if r["panel"]==panel) for a in choices[0]})


if __name__=="__main__":
    issue()
