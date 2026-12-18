"""Train only the field encoder/heads; no reward, map or candidate identity at inference."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from gsroad_project import OUT,STORE,geo,sha,digest,read

ARMS=(*geo.ARMS,"A8","B8","C8")
SEEDS=(731,732)
STEPS=220


def conv(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=conv(35,16)
        self.down=conv(16,24,2)
        self.scene=nn.Sequential(conv(24,32,2),conv(32,32),conv(32,32))
        self.mid=conv(56,24)
        self.end=nn.Sequential(conv(40,16),nn.Conv2d(16,2,1))

    def forward(self,x):
        a=self.stem(x)
        b=self.down(a)
        c=self.scene(b)
        def up(y):
            return F.interpolate(y,scale_factor=2,mode="bilinear",align_corners=False)
        d=self.mid(torch.cat([b,up(c)],1))
        v=self.end(torch.cat([a,up(d)],1)).float()
        return 8.*torch.tanh(v[:,0]),v[:,1]


def folds(rows):
    fit=np.array([r["split"]=="fit" for r in rows])
    drives=np.array([r["drive"] for r in rows])
    keys=sorted(set(drives[fit]),key=lambda k:(-(drives==k).sum(),k))
    grouped=[[],[],[]]
    sizes=[0,0,0]
    for k in keys:
        j=int(np.argmin(sizes))
        grouped[j].append(k)
        sizes[j]+=int((drives==k).sum())
    blocks=[]
    for ds in grouped:
        use=np.isin(drives,ds)
        blocks.append((np.flatnonzero(fit&~use),np.flatnonzero(use)))
    blocks.append((np.flatnonzero(fit),np.flatnonzero(~fit)))
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in blocks])),np.arange(len(rows)))
    for a,b in blocks:
        assert fit[a].all() and set(drives[a]).isdisjoint(drives[b])
    return blocks,grouped


def targets(rows):
    # Only fit labels go to device. Deliberately poison all others before indexing.
    path=OUT/"labels_wide.npz"
    info=read(path.with_suffix(".json"))
    assert sha(path)==info["data"] and tuple(info["sdf"]["origin_m"])==geo.START
    with np.load(path) as z,np.load(OUT/"inputs.npz") as obs:
        np.testing.assert_array_equal(z["token"],[r["token"] for r in rows])
        np.testing.assert_array_equal(z["token"],obs["token"])
        xy=np.rint((obs["xy"]-geo.START)/geo.STEP).astype(int).reshape(len(rows),-1,2)
        truth=z["sdf"].astype(np.float32)
    assert truth.shape==(len(rows),*geo.SIZE)
    truth[np.array([r["split"]!="fit" for r in rows])]=np.nan
    label=torch.tensor(truth,device="cuda")
    roi=np.zeros_like(truth)
    roi[np.arange(len(xy))[:,None],xy[...,0],xy[...,1]]=1.
    mask=F.max_pool2d(torch.from_numpy(roi).cuda()[:,None],13,1,6)[:,0]
    return label,(.08+.92*mask)*(1.+3.*(label.abs()<=1.))


def optimize(x,xy,y,wt,train,test,seed,steps,output=None):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Field().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    def predict(j):
        u=torch.cat((x[j],xy.expand(len(j),-1,-1,-1)),1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return net(u)
    trainids=torch.as_tensor(rng.choice(train,size=(steps,10),replace=True),device="cuda")
    for i,ix in enumerate(trainids):
        if i==int(.8*steps):
            opt.param_groups[0]["lr"]=.0006
        sdf,sign=predict(ix)
        truth=y[ix]
        loss=F.smooth_l1_loss(sdf,truth,beta=.5,reduction="none")
        loss=loss+F.binary_cross_entropy_with_logits(sign,(truth>=0.).float(),reduction="none")
        obj=(wt[ix]*loss).sum()/wt[ix].sum()
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
    assert torch.isfinite(obj)
    net.eval()
    if output:
        torch.save(net.state_dict(),output)
    with torch.inference_mode():
        result=[]
        for j in range(0,len(test),16):
            result.append(torch.stack(predict(torch.as_tensor(test[j:j+16],device="cuda")),1).cpu().numpy())
    return np.concatenate(result),float(obj.item())


def run(keys,smoke):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    rows=read(OUT/"roster.json")["rows"]
    ids=[r["token"] for r in rows]
    blocks,groups=folds(rows)
    y,w=targets(rows)
    coords=(geo.mesh("cuda")/torch.tensor([60.,32.],device="cuda")).permute(2,0,1)[None].half()
    folder=OUT/"trained"
    folder.mkdir(exist_ok=True)
    for arm in keys:
        tic=time.monotonic()
        meta=OUT/("projected8.json" if arm.endswith("8") else "projected.json")
        cfg=read(meta)
        assert cfg["module"]==sha(Path(geo.__file__))
        f=cfg["files"][arm]
        assert digest(f["path"])==f["digest"]
        signature=dict(code=sha(Path(__file__)),projected=sha(meta),inputs=sha(OUT/"inputs.npz"),
            labels=sha(OUT/"labels_wide.json"),roster=sha(OUT/"roster.json"),
            protocol=sha(OUT/"PROTOCOL.md"),supplement=sha(OUT/"EIGHT.md"))
        done=folder/(arm+".json")
        if done.exists():
            assert signature==read(done)["refs"] and sha(done.with_suffix(".npz"))==read(done)["data"]
            continue
        x=torch.as_tensor(np.load(f["path"],mmap_mode="c"),device="cuda")
        assert x.shape==(len(rows),33,*geo.SIZE)
        if smoke:
            p,loss=optimize(x,coords,y,w,blocks[0][0],blocks[0][1][:16],SEEDS[0],10)
            assert np.isfinite(p).all()
            print("smoke",arm,p.shape,loss,flush=True)
            continue
        p=np.zeros((len(rows),2,*geo.SIZE),np.float32)
        hashes={}
        logs=[]
        for j,(train,test) in enumerate(blocks):
            for seed in SEEDS:
                file=folder/(f"{arm}_{j}_{seed}.pt")
                pred,loss=optimize(x,coords,y,w,train,test,seed,STEPS,file)
                assert np.isfinite(pred).all()
                p[test]+=pred/len(SEEDS)
                hashes[file.name]=sha(file)
                logs.append([j,seed,len(train),len(test),loss])
            print(arm,j,len(test),round(time.monotonic()-tic,1),flush=True)
        dest=done.with_suffix(".npz")
        np.savez(dest,token=ids,sdf=p[:,0],logit=p[:,1])
        report=dict(refs=signature,weights=hashes,data=sha(dest),oof=groups,logs=logs,
            seeds=list(SEEDS),steps=STEPS,peak_mib=torch.cuda.max_memory_allocated()/2**20,
            seconds=time.monotonic()-tic)
        done.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        del x,p


def combine():
    out=OUT/"predictions.npz"
    if out.exists():
        raise FileExistsError("No overwrite")
    rows=read(OUT/"roster.json")["rows"]
    arr=dict(token=np.array([r["token"] for r in rows]))
    refs={}
    for k in ARMS:
        path=OUT/"trained"/(k+".json")
        m=read(path)
        assert m["refs"]["code"]==sha(Path(__file__)) and m["data"]==sha(path.with_suffix(".npz"))
        assert all(sha(path.parent/f)==h for f,h in m["weights"].items())
        with np.load(path.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(arr["token"],z["token"])
            for v in ("logit","sdf"):
                arr[k+"_"+v]=z[v]
        refs[path.name]=sha(path)
    np.savez(out,**arr)
    out.with_suffix(".json").write_text(json.dumps(dict(data=digest(out),sources=refs),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--combine",action="store_true")
    args=cli.parse_args()
    if args.combine:
        combine()
    else:
        run(args.arms,args.smoke)
