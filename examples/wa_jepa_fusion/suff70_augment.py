"""Exploratory state augmentation and a matched wrong-scene field control."""
from pathlib import Path
import json
import numpy as np
import torch
import gsroad_eval as ev
from suff70_data import (OUT,GS,LAB,FX,SIZES,TASKS,BLOCKS,load,sha,read,get_rows,features,labels,
                         design,distance_summary)
from suff70_probe import SEEDS,DEVICE,mlp,linear,encode
from suff70_eval import scores,summary


def wrong_scene(view,perm,fit,token):
    # Do not move a single action/vehicle corner. Only the road field comes from another window.
    with load(GS/"trained"/(view+".npz")) as z,load(LAB/"roadmargin-v1/poses.npz") as p, \
            load(FX/"inputs.npz") as bank:
        xy=p["xy"]
        np.testing.assert_array_equal(p["token"],token)
        np.testing.assert_array_equal(z["token"],token)
        sdf=z["sdf"]
        result=[]
        expected=bank[view][:len(token)]
        for j in range(0,len(token),64):
            i=slice(j,j+64)
            sample=ev.Sample(xy[i],(-4.,-24.),.5,(128,112))
            assert sample.inside.all()
            np.testing.assert_array_equal(sample(sdf[i]).astype(np.float32),expected[i])
            result.append(sample(sdf[perm[i]]).astype(np.float32))
    x=distance_summary(np.concatenate(result))
    values=x[fit].reshape(-1,x.shape[-1]).astype(float)
    return ((x-values.mean(0))/values.std(0).clip(.001)).clip(-6.,6.).astype(np.float32)


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    token,part,drive=get_rows()
    fit,test=part=="fit",part=="test"
    blocks,perm=features(token,part,drive)
    sets=[torch.tensor(np.flatnonzero(np.repeat(part==k,25)),device=DEVICE)
          for k in ("fit","cal","test")]
    y,m=labels(token)
    value=encode(y,m)
    value[np.repeat(test,25)]=np.nan
    truth=torch.tensor(value,device=DEVICE)
    output={}
    forecasts={"token":token[test]}
    with load(OUT/"predictions.npz") as base:
        np.testing.assert_array_equal(token[perm],base["permutation"])
        base_loss={k:scores(base[k].astype(float).mean(0),y[test],m[test])
                   for k in ("current","history","B8","C8","state")}
    for view in ("B8","C8"):
        ctrl=wrong_scene(view,perm,fit,token)
        for extra in ("wrong","current","history"):
            key=view+"_"+extra
            parts=BLOCKS[extra] if extra!="wrong" else BLOCKS["state"]
            BLOCKS[key]=(*parts,view)
            inputs=dict(blocks)
            if extra=="wrong":
                inputs[view]=ctrl
            x=torch.from_numpy(design(inputs,perm,key)).to(DEVICE)
            models=[mlp(x,truth,sets,seed) for seed in SEEDS]
            pred=np.stack([p.reshape(int(test.sum()),25,-1) for p,_ in models])
            ridge,penalty=linear(x,truth,sets)
            ridge=ridge.reshape(int(test.sum()),25,-1)
            forecasts[key]=pred
            forecasts[key+"_ridge"]=ridge
            error=scores(pred.astype(float).mean(0),y[test],m[test])
            base_loss[key]=error
            result=summary(error,drive[test])[0]
            output[key]=dict(mean=result.tolist(),equal_window=error.mean(0).tolist(),
                ridge_brier=summary(scores(ridge,y[test],m[test]),drive[test])[0][:,1].tolist(),
                stopping=[k for _,k in models],ridge_penalty=penalty)
            print(key,np.round(result[:,0],4),flush=True)
    diffs={}
    for v in ("B8","C8"):
        for a,b in [(v+"_wrong",v),("state",v+"_current"),("current",v+"_current"),
                    (v+"_current",v+"_history")]:
            gain=base_loss[a]-base_loss[b]
            avg,g=summary(gain,drive[test])
            diffs[b+"_vs_"+a]=dict(avg=avg[:,0].tolist(),equal_window=gain.mean(0)[:,0].tolist(),
                    per_drive={k:arr[:,0].tolist() for k,arr in g.items()})
    path=OUT/"augment.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**forecasts)
    meta=dict(source=sha(Path(__file__)),data=sha(path),tasks=TASKS,primary=sha(OUT/"predictions.json"),
              arms=output,gains=diffs,scope="Exploratory only. No changes to the primary test or planner.")
    with path.with_suffix(".json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
