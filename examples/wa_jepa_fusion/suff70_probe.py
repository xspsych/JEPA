"""Frozen-state probes. Neither the planner nor the camera encoders are updated."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch import nn
from suff70_data import (OUT,GS,CF,FX,V3,sha,get_rows,features,labels,design,TASKS,SIZES,BLOCKS)

SEEDS=(421,422,423)
DEVICE="cuda"
EPOCHS=20
WIDTH=sum(SIZES)


def encode(y,m):
    parts=[]
    for j,k in enumerate(SIZES):
        a=np.eye(k,dtype=np.float32)[y[...,j]]
        parts.append(a*m[...,j,None])
    return np.concatenate(parts,-1).reshape(-1,WIDTH)


def log_prob(x):
    return torch.cat([v.log_softmax(-1) for v in x.split(SIZES,dim=-1)],1)


def mlp(x,y,split,seed):
    torch.manual_seed(seed)
    gen=torch.Generator(device=DEVICE).manual_seed(seed+1)
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.SiLU(),nn.Dropout(.1),
                      nn.Linear(128,64),nn.SiLU(),nn.Linear(64,WIDTH)).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005,fused=True)
    best=np.inf
    tr,cal,te=split
    xc,yc=x[cal],y[cal]
    for epoch in range(EPOCHS):
        net.train()
        for j in tr[torch.randperm(len(tr),generator=gen,device=DEVICE)].split(768):
            loss=-(log_prob(net(x[j]))*y[j]).sum()/(len(j)*len(TASKS))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            loss=float(-(log_prob(net(xc))*yc).sum()/yc.sum())
        if loss<best:
            best,stop=loss,epoch+1
            checkpoint={k:w.detach().clone() for k,w in net.state_dict().items()}
    net.load_state_dict(checkpoint)
    with torch.inference_mode():
        return log_prob(net(x[te])).exp().cpu().numpy(),stop


def linear(x,y,split):
    """Multiresponse ridge. Score only the Brier loss after projection to the simplex."""
    fit,cal,test=split
    keep=(x[fit].abs().sum(0)>0)
    z=x[:,keep]
    z=torch.cat((z,z.new_ones(len(z),1)),1)
    out=[]
    penalties=[]
    for target in y.split(SIZES,dim=1):
        train=fit[target[fit].sum(1)>0]
        check=cal[target[cal].sum(1)>0]
        u=z[train]
        gram=(u.T@u).double()
        cross=(u.T@target[train]).double()
        reg=torch.eye(gram.shape[-1],device=DEVICE,dtype=torch.float64)
        reg[-1,-1]=0.
        best=np.inf
        for lam in (1.,10.,100.,1000.,10000.):
            w=torch.linalg.solve(gram+reg*lam,cross).float()
            def probabilities(index):
                raw=z[index]@w
                ordered=raw.sort(dim=1,descending=True).values
                threshold=((ordered.cumsum(1)-1.)/torch.arange(1,1+raw.shape[1],device=DEVICE)).amax(1)
                return (raw-threshold[:,None]).clamp_min(0.)
            value=float((probabilities(check)-target[check]).square().sum(1).mean())
            if value<best:
                selected,penalty,best=probabilities(test),lam,value
        out.append(selected)
        penalties.append(penalty)
    return torch.cat(out,1).cpu().numpy(),penalties


def run():
    start=time.perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    tokens,split,drive=get_rows()
    te=split=="test"
    y,m=labels(tokens)
    blocks,perm=features(tokens,split,drive)
    assert m[te].all()
    sets=[torch.tensor(np.flatnonzero(np.repeat(split==part,25)),device=DEVICE)
          for part in ("fit","cal","test")]
    # Never provide any test target to a fitting routine.
    values=encode(y,m)
    values[np.repeat(te,25)]=np.nan
    truth=torch.tensor(values,device=DEVICE)
    info={}
    preds=dict(token=tokens[te],drive=drive[te],target=y[te],mask=m[te],permutation=tokens[perm])
    for key in BLOCKS:
        x=torch.from_numpy(design(blocks,perm,key)).to(DEVICE)
        results=[mlp(x,truth,sets,seed) for seed in SEEDS]
        pred=np.stack([a for a,_ in results])
        ridge,weights=linear(x,truth,sets)
        for prob in (pred.mean(0),ridge):
            assert np.isfinite(prob).all() and prob.min()>=0
            for v in np.split(prob,np.cumsum(SIZES)[:-1],axis=1):
                np.testing.assert_allclose(v.sum(1),1.,atol=2.e-6)
        preds[key]=pred.reshape(len(SEEDS),int(te.sum()),25,WIDTH)
        preds[key+"_ridge"]=ridge.reshape(int(te.sum()),25,WIDTH)
        info[key]=dict(stopping_epoch=[s for _,s in results],ridge=weights)
        print(key,info[key],round(time.perf_counter()-start,1),flush=True)
    target=OUT/"predictions.npz"
    with target.open("xb") as f:
        np.savez_compressed(f,**preds)
    sources=[OUT/k for k in ("PROTOCOL.md","inputs.json","history.json")]
    sources.extend([GS/"roster.json",FX/"inputs.json",GS/"labels_wide.json",V3/"labels.json",
                    CF/"states.json",Path(__file__).with_name("suff70_data.py")])
    report=dict(source=sha(Path(__file__)),data=sha(target),seeds=SEEDS,epochs=EPOCHS,
                tasks=TASKS,sizes=SIZES,blocks=BLOCKS,selection=info,columns=int(x.shape[1]),
                refs={p.relative_to(LABROOT).as_posix():sha(p) for p in sources},
                samples={k:int((split==k).sum()) for k in ("fit","cal","test")})
    target.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


LABROOT=Path(__file__).resolve().parents[2]

if __name__=="__main__":
    run()
