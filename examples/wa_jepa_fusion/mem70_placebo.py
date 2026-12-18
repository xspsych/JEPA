"""Fixed-weight history replacement after signing. Diagnostic only, never scores or issues actions."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from mem70_train import (mw,OUT,GS,torch,DEVICE,get_rows,verify,load,read,sha,save,digest)
from mem70_eval import loss,score
from suff70_data import labels,CF
N=32


def donors(test,drive):
    with np.load(GS/"inputs.npz") as z:
        frames=z["indices"][test]
    overlap=(frames[:,None,:,None]==frames[None,:,None,:]).any((2,3))
    rng=np.random.default_rng(14127)
    table=[]
    for _ in range(N):
        ix=np.arange(len(drive))
        for g in np.unique(drive):
            group=np.flatnonzero(drive==g)
            blocked=overlap[np.ix_(group,group)]
            i,j=linear_sum_assignment(np.where(blocked,1.e6,rng.random(blocked.shape)))
            assert not blocked[i,j].any()
            ix[group[i]]=group[j]
        assert not overlap[np.arange(len(ix)),ix].any() and (drive==drive[ix]).all()
        table.append(ix)
    return np.stack(table)


def historical_columns():
    # Three rows of [ego(7), camera(192)], then 3x16x10 raw observations and three timestamps.
    frames=np.arange(597).reshape(3,199)
    return dict(ego=np.r_[frames[:,:7].ravel(),1077:1080],camera=frames[:,7:].ravel(),
                objects=np.arange(597,1077),all=np.arange(1080))


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    verify(read(OUT/"signatures.json"))
    lock=read(OUT/"locked.json")
    tokens,part,drives=get_rows()
    test=np.flatnonzero(part=="test")
    drive=drives[test]
    y,mask=labels(tokens)
    y,mask=y[test],mask[test]
    with load(CF/"states.npz") as z:
        path=(z["y"][test][:,:,[0,1,3],0]*20.<2.).astype(int)@np.array([4,2,1])
        usable=z["mask"][test][:,:,[0,1,3],0].all(2)
    truth,keep=np.dstack((y,path)),np.dstack((mask,usable))
    assert keep.all()
    with load(OUT/"cache.npz") as z,np.load(OUT/"norm.npz") as norm:
        np.testing.assert_array_equal(z["token"][:len(tokens)],tokens)
        blocks=mw.normalize({k:z[k][test] for k in mw.FIELDS},norm)
    n=len(test)
    permutations=donors(test,drive)
    data={}
    with np.load(OUT/"test.npz") as f:
        for arm in ("B8_history","C8_history","B8_memory","C8_memory"):
            x=tuple(torch.as_tensor(a,device=DEVICE) for a in mw.design(blocks,arm,np.arange(n)))
            nets=[]
            for item in lock["records"][arm]:
                net=mw.Readout(x[0].shape[1]).eval().to(DEVICE)
                net.load_state_dict(torch.load(OUT/"models"/item["path"],weights_only=True,map_location=DEVICE))
                nets.append(net)
            def predict(s,q,r):
                with torch.autocast(DEVICE,dtype=torch.bfloat16):
                    raw=[net(s,q,r) for net in nets]
                return torch.stack([mw.predict(v.float()) for v in raw]).cpu().numpy()
            orig=predict(*x)
            np.testing.assert_array_equal(orig,f[arm])
            base=loss(orig.astype(float).mean(0),truth,keep)
            data[arm]={}
            if arm.endswith("history"):
                for key,column in historical_columns().items():
                    j=x[0].shape[1]-1080+torch.as_tensor(column,device=DEVICE)
                    diff=[]
                    for perm in permutations:
                        s=x[0].clone()
                        s[:,j]=x[0][torch.as_tensor(perm,device=DEVICE)][:,j]
                        p=predict(s,*x[1:]).astype(float).mean(0)
                        diff.append(loss(p,truth,keep)-base)
                    report=score(np.mean(diff,0),drive)
                    r=np.stack([score(d,drive)["nll"] for d in diff])
                    report["positive_repeats"]=(r>0.).sum(0).tolist()
                    report["range"]=[r.min(0).tolist(),r.max(0).tolist()]
                    data[arm][key]=report
            else:
                for key in ("reset_tracks","reset_filter","reset_both"):
                    s,q,r=[a.clone() for a in x]
                    if key!="reset_filter":
                        # The static geometry must be transformed with the dynamic feature scaling.
                        with np.load(OUT/"norm.npz") as norm:
                            with load(OUT/"cache.npz") as src:
                                static=src["static"][test]
                            reset=((static-norm["dynamic_mean"])/norm["dynamic_std"]).clip(-6.,6.)
                            q[:,:,104:]=torch.as_tensor(reset,device=DEVICE)
                    if key!="reset_tracks":
                        with np.load(OUT/"norm.npz") as norm:
                            reset=(-norm["ema_mean"]/norm["ema_std"]).clip(-6.,6.)
                            s[:,327:526]=torch.as_tensor(reset,device=DEVICE)
                    p=predict(s,q,r).astype(float).mean(0)
                    data[arm][key]=score(loss(p,truth,keep)-base,drive)
            print(arm,{k:[round(v["nll"][i],4) for i in (0,2,5)] for k,v in data[arm].items()},flush=True)
    save(OUT/"placebo.json",dict(source=sha(Path(__file__)),refs=digest([OUT/"signatures.json",
        GS/"inputs.npz",Path(__file__).with_name("mem70_eval.py")]),tasks=mw.TASKS,seed=14127,
        replacement="Same-drive windows without shared main camera images. Positive means removal worsens loss.",
        repeats=N,donors=permutations.tolist(),results=data))


if __name__=="__main__":
    run()
