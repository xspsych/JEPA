"""Train the nested half-second / two-second predictors and close the feedback loop."""
import time
from pathlib import Path
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from value70_train import tv,weights
from horizon70_data import (OUT,V3,V6,hr,np,read,sha,write,load_train,training_targets,
                            contexts,train_stats,inputs,nomination)

MODES=("flat","hier","memory")
SEEDS=(721,722)
EPOCHS=16


def get_widths(x):
    return {k:v.shape[-1] for k,v in x.items()}


def visual_loss(net,x,z,recorded,links,i):
    start=net.start(x["shared"][i],x["memory"][i])
    _,fine,coarse=net.rollout(start,recorded[i],True)
    errors=[]
    for col,offset in enumerate(hr.TIMES):
        j=links[i,col]
        ok=j>=0
        if ok.any():
            future=z[j[ok]]
            errors.append((fine[offset][ok]-future).square().mean())
            if offset in coarse:
                errors.append((coarse[offset][ok]-future[:,:hr.SLOW]).square().mean())
    return torch.stack(errors).mean() if errors else start.sum()*0.


def learner(d,x,z,truth,stats,mode,seed):
    torch.manual_seed(seed)
    net=hr.Horizon(get_widths(x),mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    current=torch.tensor(truth["now"],dtype=torch.float32)
    full=torch.tensor((d["hard"].min(2)>=1.-1.e-10),dtype=torch.float32)
    future=torch.tensor(truth["joint"],dtype=torch.float32)
    present=torch.tensor(d["present"],dtype=torch.bool)
    recorded=torch.tensor(hr.normalize(truth["logged"],"commands",stats))
    links=torch.tensor(truth["links"],dtype=torch.long)
    w=torch.tensor(weights(d["drive"]),dtype=torch.float32)
    wt=torch.zeros_like(w)
    wt[present]=torch.tensor(weights(d["drive"][d["present"]]),dtype=torch.float32)/present.float().mean()
    for ep in range(EPOCHS):
        order=np.random.default_rng(seed+ep*1000).permutation(len(w))
        for first in range(0,len(order),48):
            i=order[first:first+48]
            now,tail,passed=net(**{k:a[i] for k,a in x.items()})
            q=now[:,:,0].sigmoid()
            actual=current[i,:,0]
            hard=F.binary_cross_entropy_with_logits(now[:,:,1:],current[i,:,1:],reduction="none")
            def rel(pred,target):
                return (pred-pred[:,:1]-target+target[:,:1]).square()
            primary=hard.mean(1).sum(1)+2.*((q-actual).square()+rel(q,actual)).mean(1)
            primary=primary+.25*F.binary_cross_entropy_with_logits(passed,full[i],reduction="none").mean(1)
            joint=tail[:,:,:,0]
            target=future[i,:,:,0]
            reliability=F.binary_cross_entropy(tail[:,:,:,1].clamp(1.e-6,1.-1.e-6),future[i,:,:,1],reduction="none")
            ahead=2.*((joint-target).square()+rel(joint,target)).mean((1,2))+.35*reliability.mean((1,2))
            # Back up the value of the best continuation into the current action.
            ahead=ahead+rel(joint.max(2).values,target.max(2).values).mean(1)
            loss=(w[i]*primary+wt[i]*ahead).mean()
            if mode!="flat":
                loss=loss+.30*visual_loss(net,x,z,recorded,links,i)
            if not torch.isfinite(loss):
                raise ArithmeticError("nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def forecast(nets,x):
    output={}
    for mode,batch in nets.items():
        per_seed=[]
        for net in batch:
            runs=[net(**{k:v[i:i+48] for k,v in x.items()}) for i in range(0,len(x["local"]),48)]
            raw,second,safe=[torch.cat(head) for head in zip(*runs,strict=True)]
            first=raw.sigmoid()
            assert (second[...,0]<=first[:,:,0,None]+1.e-6).all()
            assert (second[...,1]<=safe.sigmoid()[:,:,None]+1.e-6).all()
            per_seed.append([first.numpy().astype(float),second.numpy().astype(float)])
        output[mode]=tuple(np.mean(head,axis=0) for head in zip(*per_seed,strict=True))
    return output


def readouts(paths,pred,multi):
    compare={m:hr.pick(paths,*pred[m],"replan") for m in MODES}
    for tag in ("present","fixed"):
        compare[tag]=hr.pick(paths,*pred["memory"],tag)
    compare["distilled"]=hr.pick(paths,*pred["memory"],"replan",multi)
    return compare


def report(d,models,cut):
    valid=d["present"]
    q=d["q"][:,:,0]
    def policy(k):
        j=np.arange(len(k)),k
        lost=(d["hard"][j]<d["hard"][:,0]-1.e-10).any(1)
        gained=(d["hard"][j]>d["hard"][:,0]+1.e-10).any(1)&~lost
        return dict(changed=int((k>0).sum()),lost=int(lost.sum()),gained=int(gained.sum()),
                    current_delta=float(100*(q[j]-q[:,0]).mean()))
    info={}
    for name,p in models.items():
        key=name if name in MODES else "memory"
        k=p.select(cut[name])
        info[name]=dict(actual=policy(k),low=policy(p.select(.02)),usable_changes=int(((k>0)&valid).sum()))
    return info


def heldout(d,truth,pred,props,cut):
    valid=d["present"]
    joint=truth["joint"][valid]
    info=report(d,props,cut)
    performance={}
    for mode,(now,tail) in pred.items():
        f=tail[valid]
        err=f[...,0]-joint[...,0]
        by_drive={}
        for dr in set(d["drive"][valid]):
            by_drive[dr]=float(np.abs(err[d["drive"][valid]==dr]).mean())
        regret=joint[...,0].max(2)-np.take_along_axis(joint[...,0],f[...,0].argmax(2)[:,:,None],2)[:,:,0]
        performance[mode]=dict(joint_mae=float(np.abs(err).mean()),joint_macro=float(np.mean(list(by_drive.values()))),
               brier=float(((f[...,1]-joint[...,1])**2).mean()),by_drive=by_drive,
               per_parent_regret=float(regret.mean()),current_mae=float(np.abs(now[:,:,0]-d["q"][:,:,0]).mean()))
    # For a fixed first step, can predicted recovery improve over the first template?
    for tag,p in props.items():
        mode=tag if tag in MODES else "memory"
        probs=pred[mode][1][valid,...,0]
        ids=probs.argmax(2)
        if tag in ("present","fixed"):
            ids=np.zeros_like(ids)
        k=p.select(cut[tag])[valid]
        j=np.arange(len(k))
        selected=joint[j,k,ids[j,k],0]
        unchanged=joint[j,0,ids[j,0],0]
        info[tag].update(replay=float(100*selected.mean()),
                 delta_from_original_same_tail_policy=float(100*(selected-unchanged).mean()),
                 delta_vs_fixed_A=float(100*(selected-joint[:,0,0,0]).mean()),
                 tail_changed=int((ids[j,k]!=0).sum()))
    return dict(n=len(d["token"]),available=int(valid.sum()),policies=info,forecast=performance)


@torch.inference_mode()
def probe(nets,d,x,z,stats,truth):
    u=torch.tensor(hr.normalize(truth["logged"],"commands",stats))
    link=truth["links"]
    runs={}
    for mode in ("hier","memory"):
        preds=[]
        for net in nets[mode]:
            _,fine,coarse=net.rollout(net.start(x["shared"],x["memory"]),u,True)
            preds.append((fine,coarse))
        for level in (0,1):
            for i,k in enumerate(hr.TIMES):
                if k not in preds[0][level]:
                    continue
                ok=link[:,i]>=0
                width=(hr.DIM,hr.SLOW)[level]
                future=z[link[ok,i],:width]
                guessed=torch.stack([v[level][k][ok] for v in preds]).mean(0)
                baseline=z[ok,:width]
                key=("fine","slow")[level]+"_"+str(k)
                stats0=runs.setdefault(key,dict(n=int(ok.sum()),seconds=.5*k,hold=float((future-baseline).square().mean().sqrt())))
                stats0[mode]=float((guessed-future).square().mean().sqrt())
    return runs


def save(models,stats):
    values={**stats}
    for name,ensemble in models.items():
        for i,net in enumerate(ensemble):
            for k,v in net.state_dict().items():
                values[f"{name}__{i}__"+k]=v.detach().numpy()
    np.savez_compressed(OUT/"horizon.npz",**values)


def restore(path,widths):
    with np.load(path,allow_pickle=False) as f:
        arrays=dict(f)
    stats={k:v for k,v in arrays.items() if "__" not in k}
    models={}
    for mode in MODES:
        group=[]
        for i in range(len(SEEDS)):
            prefix=f"{mode}__{i}__"
            net=hr.Horizon(widths,mode)
            net.load_state_dict({k[len(prefix):]:torch.tensor(v) for k,v in arrays.items() if k.startswith(prefix)})
            group.append(net.eval().requires_grad_(False))
        models[mode]=group
    return models,stats


def main():
    torch.set_num_threads(3)
    pooled=contexts()
    blocks=load_train()
    fit=blocks["fit"]
    stats=train_stats(fit,pooled)
    x,z=inputs(fit,pooled,stats)
    truth=training_targets(fit)
    print("train WA pairs",(truth["links"]>=0).sum(0),flush=True)
    models={m:[] for m in MODES}
    start=time.monotonic()
    for seed in SEEDS:
        for m in MODES:
            models[m].append(learner(fit,x,z,truth,stats,m,seed))
            print("trained",m,seed,"seconds",round(time.monotonic()-start,1),flush=True)
    save(models,stats)
    cal=blocks["cal"]
    xc,_=inputs(cal,pooled,stats)
    calp=forecast(models,xc)
    saved,st=restore(OUT/"horizon.npz",get_widths(x))
    again=forecast(saved,inputs(cal,pooled,st)[0])
    for m in MODES:
        for a,b in zip(calp[m],again[m],strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-6)
    pc=readouts(cal["paths"],calp,nomination(cal))
    cut={name:tv.calibrate(p,cal["hard"],cal["q"][:,:,0]) for name,p in pc.items()}
    calibration=report(cal,pc,cut)
    assert all(v["actual"]["lost"]==0 for v in calibration.values())
    conf=dict(model=sha(OUT/"horizon.npz"),protocol=sha(OUT/"PROTOCOL.md"),code=sha(Path(__file__)),
        inputs=sha(Path(__file__).with_name("horizon70_data.py")),module=sha(Path(hr.__file__)),
        stats=get_widths(x),contexts=sha(OUT/"context.json"),labels=sha(V3/"labels.json"),
        companion=sha(V6/"student.npz"),thresholds=cut,calibration=calibration,
        seeds=SEEDS,epochs=EPOCHS,links=(truth["links"]>=0).sum(0).tolist())
    write(OUT/"locked.json",conf)
    print("locked",cut,flush=True)
    test=blocks["test"]
    xt,zt=inputs(test,pooled,stats)
    actual=training_targets(test)
    pred=forecast(models,xt)
    pt=readouts(test["paths"],pred,nomination(test))
    hold=heldout(test,actual,pred,pt,cut)
    hold["latent"]=probe(models,test,xt,zt,stats,actual)
    hold["locked"]=sha(OUT/"locked.json")
    write(OUT/"holdout.json",hold)
    print("held",hold["forecast"],hold["latent"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
