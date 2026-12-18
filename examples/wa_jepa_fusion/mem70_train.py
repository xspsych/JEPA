"""Train common-capacity readouts. Only fit and calibration windows can update the models and cuts."""
import os
import time
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from suff70_data import get_rows,load,shuffle_indices,GS,CF,V3
from roadfix_train import (cohort,previous,BASE,ADV,read,sha,save,fw,tv,rt,evaluate,OLD_CUT)
from mem70_cache import OUT
from qinmeng_worldmodel import memory_world as mw

EPOCHS=20
DEVICE="cuda"


def digest(files):
    return {Path(os.path.relpath(f.resolve(),OUT)).as_posix():sha(f) for f in files}


def verify(refs):
    for f,h in refs.items():
        assert sha(OUT/f)==h,f


def build_targets(tokens,idx,hard,q):
    with load(CF/"states.npz") as z:
        np.testing.assert_array_equal(z["token"],tokens)
        values=z["y"][idx]
        m=z["mask"][idx].astype(bool)
    nearest=20.*values[:,:,:,0]
    valid=m[:,:,0,0]
    near=(nearest[:,:,[0,1,3]]<2.).astype(int)
    pattern=near@np.array([4,2,1])
    dac=hard[:,:,1]<1.-1.e-10
    y=np.stack([np.digitize(nearest[:,:,0],[2.,5.,10.]),values[:,:,0,3].astype(int),
                dac,(hard<1.-1.e-10).any(2),2*near[:,:,0]+dac,pattern],-1)
    mask=np.stack([valid,m[:,:,0,3],np.ones_like(valid),np.ones_like(valid),valid,
                   m[:,:,[0,1,3],0].all(2)],-1)
    encoded=[np.eye(size,dtype=np.float32)[y[:,:,j]]*mask[:,:,j,None] for j,size in enumerate(mw.SIZES)]
    pair=np.stack((q,dac&~dac[:,:1],~dac&dac[:,:1]),-1)
    return np.concatenate([*encoded,pair],-1).astype(np.float32),y,mask


def inputs(tokens,fit):
    with load(OUT/"cache.npz") as z:
        n=len(tokens)
        np.testing.assert_array_equal(z["token"][:n],tokens)
        assert z["complete"][:n].all()
        data={k:z[k][:n] for k in mw.FIELDS}
    params=mw.scale(data,fit)
    return mw.normalize(data,params),params


def fit_one(x,y,count,seed,path):
    torch.manual_seed(seed)
    g=torch.Generator(device=DEVICE).manual_seed(seed+11)
    model=mw.Readout(x[0].shape[1]).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.005,fused=True)
    def forward(index):
        with torch.autocast(DEVICE,dtype=torch.bfloat16):
            return model(*(a[index] for a in x)).float()
    best=np.inf
    for epoch in range(EPOCHS):
        model.train()
        for ix in torch.randperm(count,generator=g,device=DEVICE).split(32):
            opt.zero_grad(set_to_none=True)
            loss=mw.loss(forward(ix),y[ix])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            c=y[count:,:,:mw.WIDTH]
            score=float(-(mw.logprob(forward(slice(count,None)))*c).sum()/c.sum())
        if score<best:
            best,epoch_id=score,epoch+1
            weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    assert np.isfinite(best)
    model.load_state_dict(weights)
    with torch.inference_mode():
        probs=mw.predict(forward(slice(count,None))).cpu().numpy()
    torch.save(weights,path)
    return probs,dict(epoch=epoch_id,loss=best,path=path.name,sha=sha(path))


def calibrated(pred,curve):
    return rt.calibrate_probability(pred[:,:,mw.WIDTH+1],curve)


def plan(paths,base,pred,curve):
    prob=calibrated(pred,curve)
    return rt.revised("both",paths,base,prob,pred[:,:,mw.WIDTH])


def run():
    models=OUT/"models"
    models.mkdir(exist_ok=True)
    if (OUT/"locked.json").exists():
        raise FileExistsError("Models and thresholds already locked")
    verify(read(OUT/"cache.json")["refs"])
    tokens,split,drives=get_rows()
    fit,cal=cohort("fit"),cohort("cal")
    f,c=[np.flatnonzero(split==k) for k in ("fit","cal")]
    ix=np.r_[f,c]
    assert len(f)==791 and len(c)==175 and len(np.intersect1d(drives[f],drives[c]))==0
    np.testing.assert_array_equal(tokens[ix],np.concatenate((fit["token"],cal["token"])))
    data,params=inputs(tokens,f)
    np.savez(OUT/"norm.npz",**params)
    y,_,_=build_targets(tokens,ix,*[np.concatenate((fit[k],cal[k])) for k in ("hard","q")])
    y=torch.as_tensor(y,device=DEVICE)
    base=previous("cal.npz",cal["token"])
    old=fw.propose(cal["paths"],base["joint"],base["risk"])
    assert tv.calibrate(old,cal["hard"],cal["q"])==OLD_CUT
    files=[OUT/k for k in ("norm.npz","cache.npz","cache.json","PROTOCOL.md")]
    files.extend([Path(__file__),Path(mw.__file__),Path(fw.__file__),Path(rt.__file__),Path(tv.__file__),
        Path(__file__).with_name("suff70_data.py"),Path(__file__).with_name("roadfix_train.py"),
        Path(__file__).with_name("mem70_cache.py"),CF/"states.json",V3/"labels.json",
        GS/"roster.json",BASE/"cal.npz",ADV/"cal.npz",BASE/"locked.json"])
    meta=dict(seeds=mw.SEEDS,epochs=EPOCHS,tasks=mw.TASKS,sizes=mw.SIZES,calibration={},curves={},cuts={},
        reference=evaluate(cal,old,OLD_CUT),records={},primary="B8_memory")
    store={"token":cal["token"]}
    perm=shuffle_indices(drives)
    t=time.monotonic()
    for name in (*mw.POLICY,*mw.DIAGNOSTIC):
        x=[torch.as_tensor(v,device=DEVICE) for v in mw.design(data,name,ix,perm)]
        preds=[]
        meta["records"][name]=[]
        for seed in mw.SEEDS:
            path=models/f"{name}_{seed}.pt"
            prob,rec=fit_one(x,y,len(f),seed,path)
            files.append(path)
            meta["records"][name].append(rec)
            preds.append(prob)
        store[name]=np.stack(preds)
        if name in mw.POLICY:
            p=store[name].astype(float).mean(0)
            curve=rt.calibrator(p[:,:,mw.WIDTH+1],cal["hard"][:,:,1])
            prop=plan(cal["paths"],base,p,curve)
            cut=tv.calibrate(prop,cal["hard"],cal["q"])
            report=evaluate(cal,prop,cut)
            assert report["lost"]==report["lost_score"]==0
            meta["calibration"][name]=report
            meta["curves"][name]=curve
            meta["cuts"][name]=cut
        print(name,round(time.monotonic()-t,1),[r["epoch"] for r in meta["records"][name]],
              meta["cuts"].get(name),flush=True)
    np.savez_compressed(OUT/"cal.npz",**store)
    meta["refs"]=digest(files+[OUT/"cal.npz"])
    save(OUT/"locked.json",meta)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        run()
