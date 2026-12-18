"""Train value and per-metric harm from action pairs, splitting by physical drives."""
from pathlib import Path
from functools import lru_cache
import json,sys,pickle
import numpy as np
from peer_rank_paths import LAB,read,sha,checksum
from value70_history import original
sys.path.insert(0,str(LAB.parents[1]))
from qinmeng_worldmodel import trajectory_value as tv

DEST=LAB/"value70-v3"
V2=LAB/"recover70-v2"
MODES=("now","fixed","replan","mixed","no_history")


def write(path,obj):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=1)
def log_frames(file):
    return pickle.loads(Path(file).read_bytes())


def score(m,history):
    """Compute unpaired replay utility. Future samples deliberately omit history comfort."""
    w=np.array([5.,5.,2.,2. if history else 0.])
    return m[...,:4].prod(axis=-1)*(m[...,4:]@w)/w.sum()


def load_train():
    meta=read(DEST/"labels.json")
    assert meta["roster"]==sha(DEST/"roster.json")
    assert meta["code"]==sha(Path(__file__).with_name("value70_labels.py"))
    roster=read(DEST/"roster.json")
    assert roster["complete"]
    grouped={k:[] for k in ("fit","cal","test")}
    for record in roster["samples"]:
        token=record["token"]
        path=DEST/"training"/(token+".npz")
        assert sha(path)==meta["files"][token]
        with np.load(path,allow_pickle=False) as z:
            assert z["id"].item()==checksum([meta["id"],record]) and str(z["token"])==token
            assert record["path"]==z["paths"][0].tolist()
            a=z["paths"]
            h=original(log_frames(record["file"]),record["i"],a)
            m=z["metrics"]
            present=bool(z["valid_next"])
            first=score(m,True)
            tail=score(z["tail"],False)
            if not present:
                tail[:]=np.nan
            q=np.stack([first,first*tail[:,0],first*tail.max(axis=-1)],axis=-1)
            grouped[record["split"]].append((token,record["drive"],a,h,z["x"],m[:,:4],q,present,z["fde"]))
    result={}
    fields=("token","drive","paths","history","camera","hard","q","present","fde")
    for name,rows in grouped.items():
        result[name]={key:np.asarray(column) for key,column in zip(fields,zip(*rows),strict=True)}
    assert [len(set(d["drive"])) for d in result.values()]==[13,3,3]
    assert len(set.union(*(set(d["drive"]) for d in result.values())))==19
    assert len(set.union(*(set(d["token"]) for d in result.values())))==sum(len(d["token"]) for d in result.values())==1149
    assert sum(d["present"].sum() for d in result.values())==meta["next_rows"]
    return result


def weights(drive):
    _,index,counts=np.unique(drive,return_inverse=True,return_counts=True)
    return len(drive)/(len(counts)*counts[index])


def contrast(hard,q,src,dst):
    loss=(hard[:,dst]<hard[:,src]-1.e-10).astype(float)
    delta=q[:,dst]-q[:,src]
    return loss,delta


def fit(data,use_history):
    from sklearn.ensemble import ExtraTreesRegressor
    paths=data["paths"]
    state=tv.descriptors(paths,data["camera"],data["history"] if use_history else None)
    src=np.r_[np.zeros(24,int),np.arange(1,25)]
    dst=np.r_[np.arange(1,25),np.zeros(24,int)]
    harm,gain=contrast(data["hard"],data["q"],src,dst)
    x=tv.pairs(state,paths,src,dst)
    models={}
    for j,name in enumerate(("harm","now","fixed","replan")):
        valid=data["present"] if j>1 else np.ones(len(paths),bool)
        target=harm[valid].reshape(-1,4) if j==0 else gain[valid,:,j-1].reshape(-1)
        assert np.isfinite(target).all() and len(target)>0
        model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=16,max_features=.18,
                                 max_depth=18,n_jobs=4,random_state=731+j)
        sample_weight=np.repeat(weights(data["drive"][valid]),len(src))
        model.fit(x[valid].reshape(-1,x.shape[-1]),target,sample_weight=sample_weight)
        model.n_jobs=1
        models[name]=model
        print("fit",use_history,name,len(target),flush=True)
    return models


def decisions(models,block):
    paths=block["paths"]
    for stream,use_history,arms in (("full",True,MODES[:-1]),("short",False,MODES[-1:])):
        encoded=tv.descriptors(paths,block["camera"],block["history"] if use_history else None)
        estimate=tv.estimate(models[stream],encoded,paths)
        for name in arms:
            mode="replan" if name=="no_history" else name
            yield name,tv.propose(paths,estimate,mode),estimate


def summarize(d,k):
    q=d["q"]
    h=d["hard"]
    idx=np.arange(len(k)),k
    hard_loss=h[idx]<h[:,0]-1.e-10
    hard_rescue=h[idx]>h[:,0]+1.e-10
    left,right=q[:,0],q[idx]
    complete=d["present"]
    return dict(changes=int((k!=0).sum()),changed_successors=int(((k!=0)&complete).sum()),
        lost=int(hard_loss.any(axis=1).sum()),rescues=int(hard_rescue.any(axis=1).sum()),
        lost_by_metric=hard_loss.sum(axis=0).tolist(),score=(100*np.nanmean(right,axis=0)).tolist(),
        delta=(100*np.nanmean(right-left,axis=0)).tolist(),immediate_harm=int((right[:,0]<left[:,0]-.05).sum()),
        drive_deltas={str(t):float((right-left)[d["drive"]==t,0].mean()*100) for t in np.unique(d["drive"])})


def population(d):
    h=d["hard"]
    usable=(h>=h[:,:1]-1.e-10).all(axis=-1)
    bound=np.where(usable,d["q"][:,:,2],-np.inf).max(axis=1)
    return dict(n=len(h),drives=sorted(set(d["drive"].tolist())),successors=int(d["present"].sum()),
        original_hard_misses=int((h[:,0]<1.-1.e-10).any(1).sum()),mean_fde=float(d["fde"][:,0].mean()),
        opportunity=int((bound>d["q"][:,0,2]+.02).sum()),
        prior=summarize(d,np.zeros(len(h),int)),proxy_ceiling=float(np.nanmean(bound)*100))


def run():
    blocks=load_train()
    print("windows",[(k,len(d["token"]),d["present"].sum()) for k,d in blocks.items()],flush=True)
    models={k:fit(blocks["fit"],k=="full") for k in ("full","short")}
    cal=blocks["cal"]
    thresholds={}
    reports={}
    for name,decision,_ in decisions(models,cal):
        cut=tv.calibrate(decision,cal["hard"],cal["q"][:,:,0])
        thresholds[name]=cut
        reports[name]=summarize(cal,decision.select(cut))
        assert reports[name]["lost"]==0 and reports[name]["immediate_harm"]==0
    with (DEST/"models.pkl").open("wb") as out:
        pickle.dump(models,out,protocol=5)
    manifest=dict(thresholds=thresholds,metrics=reports,model=sha(DEST/"models.pkl"),labels=sha(DEST/"labels.json"),
        recipe=sha(DEST/"DESIGN.md"),module=sha(Path(tv.__file__)),training=sha(Path(__file__)),
        features=sha(Path(__file__).with_name("value70_history.py")))
    write(DEST/"calibration.json",manifest)
    print("frozen",thresholds,flush=True)
    # Evaluate the separate drives only after training and calibration are sealed.
    test=blocks["test"]
    checks={}
    for name,decision,_ in decisions(models,test):
        checks[name]=summarize(test,decision.select(thresholds[name]))
    summary={k:population(d) for k,d in blocks.items()}
    for name,r in checks.items():
        print("holdout",name,r["changes"],r["lost"],np.round(r["delta"],4),flush=True)
    write(DEST/"holdout.json",dict(archive=sha(DEST/"calibration.json"),results=checks,sets=summary))


if __name__=="__main__":
    run()
