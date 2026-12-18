"""Frozen WA B study. Train matched readouts and lock cal-only thresholds."""
import time
from pathlib import Path
import pickle
from threadpoolctl import threadpool_limits
import numpy as np
import torch
from torch.nn import functional as F
from query70_data import (OUT,PRIOR,tq,tv,old,checked,read,write,sha,refs,env,descriptors,
                          normalization,Inputs,VisualBank)

SEEDS=(1717,1718,1719)
BATCH=32
EPOCHS=18
TREE_CUT=read(PRIOR/"repeat/locked.json")["thresholds"]["blind_1717"]


def targets(d,device):
    now=d["q"][...,0]
    h=d["hard"]
    valid=d["present"]
    tails=old.targets(d)
    assert np.isfinite(tails[valid]).all()
    tails[~valid]=0.
    w=old.weights(d["drive"])
    weight2=np.zeros_like(w)
    weight2[valid]=old.weights(d["drive"][valid])/valid.mean()
    parts=dict(now=now,absolute=h,allpass=(h.min(2)>=1.-1.e-10),
            harm=(h<h[:,:1]-1.e-10),tail=tails,w=w,wt=weight2)
    return {k:torch.tensor(v,dtype=torch.float32,device=device) for k,v in parts.items()}


def objective(raw,y):
    # Per-window normalization retains equal drive weight. Skip unavailable future targets.
    bce=lambda a,b:F.binary_cross_entropy_with_logits(a,b,reduction="none")
    q=raw[...,0].sigmoid()
    def compare(pred,target):
        err=pred-target
        return err.square()+(err-err[:,:1]).square()
    risk=bce(raw[:,1:,1:5],y["harm"][:,1:]).sum(-1).mean(1)
    absolute=bce(raw[...,12:],y["absolute"]).sum(-1).mean(1)
    current=2.*compare(q,y["now"]).mean(1)+risk+.3*absolute+.25*bce(raw[...,5],y["allpass"]).mean(1)
    conditional=raw[...,6:12].sigmoid()
    truth=y["tail"]*y["now"][...,None]
    joint=conditional*q[...,None]
    later=(y["now"][...,None]*(conditional-y["tail"]).square()).mean((1,2))
    later=later+2.*compare(joint,truth).mean((1,2))
    later=later+compare(joint.max(2).values,truth.max(2).values).mean(1)
    return (y["w"]*current+y["wt"]*later).mean()


def learner(train,labels,mode,seed,epochs=EPOCHS):
    torch.manual_seed(seed)
    model=tq.TrajectoryQuery(train.state.size(-1),mode).to(train.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00018)
    history=[]
    for ep in range(epochs):
        sample=np.random.default_rng(seed+ep*1000).permutation(len(train.state))
        losses=[]
        model.train()
        for j in range(0,len(sample),BATCH):
            i=torch.as_tensor(sample[j:j+BATCH],device=train.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=train.device.type=="cuda"):
                raw=model(*train.get(i))
            loss=objective(raw.float(),{k:v[i] for k,v in labels.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        avg=float(torch.stack(losses).mean())
        if not np.isfinite(avg):
            raise RuntimeError("Nonfinite query objective")
        history.append(avg)
    return model.eval().requires_grad_(False),history


@torch.inference_mode()
def forecast(models,block,misalign=False):
    out={}
    for name,net in models.items():
        responses=[]
        for j in range(0,len(block.state),BATCH):
            i=slice(j,j+BATCH)
            responses.append(tq.decode(net(*block.get(i,misalign))))
        out[name]=tuple(torch.cat(v).cpu().numpy().astype(float) for v in zip(*responses,strict=True))
    return out


def averages(pred):
    combined={}
    for mode in tq.MODES:
        runs=[pred[mode+"_"+str(seed)] for seed in SEEDS]
        combined[mode]=tuple(np.mean(h,0) for h in zip(*runs,strict=True))
    return combined


def original(features):
    assert read(PRIOR/"locked.json")["model"]==sha(PRIOR/"models.pkl")
    model=pickle.loads((PRIOR/"models.pkl").read_bytes())["blind"]
    a,b=features
    return old.predict(model,(a,np.concatenate([a,b],axis=2),None))


def policies(d,pred,tree):
    vals=averages(pred)
    vals["baseline"]=tree
    att,tail=vals["attention"]
    value_now=att.copy()
    value_now[:,:,1:5]=tree[0][:,:,1:5]
    risk_now=tree[0].copy()
    risk_now[:,:,1:5]=att[:,:,1:5]
    vals["value_only"]=value_now,tail
    vals["risk_only"]=risk_now,tree[1]
    for seed in SEEDS:
        name="attention_"+str(seed)
        vals[name]=pred[name]
    options={k:old.propose(d["paths"],*v,"replan",None) for k,v in vals.items()}
    return vals,options


def save(models,stats):
    arrays=dict(stats)
    for name,model in models.items():
        arrays.update({name+"__"+k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    np.savez_compressed(OUT/"query.npz",**arrays)


def restore(device):
    weights=checked(OUT/"query.npz")
    stats={k:v for k,v in weights.items() if "__" not in k}
    models={}
    for mode in tq.MODES:
        for seed in SEEDS:
            name=mode+"_"+str(seed)
            m=tq.TrajectoryQuery(len(stats["state_center"]),mode)
            m.load_state_dict({k.split("__")[1]:torch.from_numpy(v) for k,v in weights.items()
                               if k.startswith(name+"__")})
            models[name]=m.eval().requires_grad_(False).to(device)
    return models,stats


def holdout(d,vals,choices,cuts):
    valid=d["present"]
    y=d["hard"]
    harms=(y[:,1:]<y[:,:1]-1.e-10)
    good=(y[:,1:].min(2)>=1.-1.e-10)
    tail=old.targets(d)[valid]*d["q"][valid,:,0,None]
    status=old.status(d,choices,cuts)
    for name,(now,future) in vals.items():
        q=future[valid]
        b=q.argmax(2)
        achieved=np.take_along_axis(tail,b[...,None],2)[...,0]
        risk=now[:,1:,1:5]
        keep=risk.max(-1)<=.05
        a=choices[name].select(cuts[name])[valid]
        status[name].update(current_mae=float(abs(now[:,:,0]-d["q"][:,:,0]).mean()),
            risk_brier=float(((risk-harms)**2).mean()),risk_by_component=((risk-harms)**2).mean((0,1)).tolist(),
            false_reject=int((good&~keep).sum()),wrong_pass=int((keep&harms.any(2)).sum()),
            valid_count=int(good.sum()),harm_count=int(harms.any(2).sum()),
            mae=float(abs(q-tail).mean()),fixed_A=float(achieved[:,0].mean()*100),
            all_prefixes=float(achieved.mean()*100),selected=float(achieved[np.arange(len(a)),a].mean()*100),
            brakes=int((b[:,0]==5).sum()),changes_same_cut=int((choices[name].select(TREE_CUT)>0).sum()))
    return status


def main():
    tic=time.monotonic()
    torch.set_num_threads(3)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    signature=refs()
    visual=VisualBank()
    res=env()
    data=old.load_train()
    fit,cal=data["fit"],data["cal"]
    fit_feats=descriptors(fit,res)
    stats=normalization(*fit_feats)
    train=Inputs(fit_feats,stats,visual,fit["token"],device)
    labels=targets(fit,device)
    models,losses={},{}
    for seed in SEEDS:
        for mode in tq.MODES:
            name=mode+"_"+str(seed)
            models[name],losses[name]=learner(train,labels,mode,seed)
            print(name,round(losses[name][-1],5),round(time.monotonic()-tic,1),flush=True)
    save(models,stats)
    del train,labels
    feats=descriptors(cal,res)
    block=Inputs(feats,stats,visual,cal["token"],device)
    first=forecast(models,block)
    models,stats=restore(device)
    again=forecast(models,block)
    error=max(float(abs(a-b).max()) for k in first for a,b in zip(first[k],again[k],strict=True))
    assert error<1.e-6
    _,options=policies(cal,again,original(feats))
    cuts={k:tv.calibrate(v,cal["hard"],cal["q"][:,:,0]) for k,v in options.items()}
    assert abs(cuts["baseline"]-TREE_CUT)<1.e-9
    status=old.status(cal,options,cuts)
    assert not any(v["lost"] for v in status.values())
    assert refs()==signature
    lock=dict(refs=signature,context=read(OUT/"context.json")["data"],model=sha(OUT/"query.npz"),
              thresholds=cuts,calibration=status,readback_error=error,epochs=EPOCHS,batch=BATCH,seeds=SEEDS,
              torch=str(torch.__version__),device=str(device),losses=losses)
    write(OUT/"locked.json",lock)
    print("locked",cuts,flush=True)
    test=data["test"]
    feats=descriptors(test,res)
    block=Inputs(feats,stats,visual,test["token"],device)
    pred=forecast(models,block)
    values,choices=policies(test,pred,original(feats))
    result=holdout(test,values,choices,cuts)
    # Shift visual content horizontally with fixed footprint and positions, for diagnosis only.
    shifted=forecast({k:m for k,m in models.items() if k.startswith("attention_")},block,True)
    altered=averages({**pred,**shifted})["attention"]
    mis=old.propose(test["paths"],*altered,"replan",None)
    result["shifted"]=holdout(test,{"x":altered},{"x":mis},{"x":cuts["attention"]})["x"]
    write(OUT/"holdout.json",dict(arms=result,locked=sha(OUT/"locked.json")))
    print("held",[(k,round(v["risk_brier"],5),v["false_reject"],v["wrong_pass"]) for k,v in result.items()])


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
