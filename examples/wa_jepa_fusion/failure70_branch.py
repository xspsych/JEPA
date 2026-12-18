"""Offline matched counterfactual supervision with current-observation-only continuation plans."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict,Counter
import argparse
import os
import time
import json
import hashlib
import value70_labels as vl
from peer_rank_paths import LAB,read,sha

OUT=LAB/"failure70-v1"/"branch"
SOC=LAB/"social70-v2"
V3=LAB/"value70-v3"


def start():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    vl.start()
    global bank
    with vl.np.load(SOC/"tail.npz",allow_pickle=False) as z:
        bank=dict(zip(z["token"],z["paths"],strict=True))


def run(args):
    row,digest=args
    np=vl.np
    t=row["token"]
    file=OUT/(t+".npz")
    if file.exists():
        with np.load(file,allow_pickle=False) as z:
            assert z["version"].item()==digest and z["token"].item()==t
            return float(z["error"]),0
    frames=vl.load(row["file"])
    i=row["i"]
    assert frames[i]["token"]==t and i+18<len(frames) and frames[i+8]["roadblock_ids"]
    with np.load(V3/"training"/(t+".npz"),allow_pickle=False) as data:
        paths=data["paths"]
        original=data["metrics"]
        old_tail=data["tail"]
        flag=bool(data["valid_next"])
    initial=vl.cache_for(frames,i)
    metrics,states,_=vl.evaluate_now(initial,paths,False)
    err=float(abs(metrics-original).max())
    if err>1.e-7:
        raise ValueError(("First-stage score mismatch",t,err))
    after=vl.cache_for(frames,i+8)
    assert bank[t].shape==(6,8,3)
    np.testing.assert_allclose(bank[t][1:],vl.recover(bank[t][0]),atol=1.e-9,rtol=0)
    tail=vl.evaluate_next(after,states,bank[t][0])
    assert tail.shape==(25,6,8) and np.isfinite(tail).all()
    if flag:
        original_next=vl.evaluate_next(after,states,np.asarray(row["next_path"],float))
        err=max(err,float(np.abs(original_next-old_tail).max()))
        if err>1.e-7:
            raise ValueError(("Continuation replay mismatch",t,err))
    with file.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream,token=t,version=digest,tail=tail,request=bank[t],error=err,
                            original_check=flag,initial_metrics=metrics)
    file.with_suffix(".part").replace(file)
    return err,1


def schedule():
    import numpy as np
    roster=read(V3/"roster.json")
    labels=read(V3/"labels.json")
    assert labels["roster"]==sha(V3/"roster.json")
    assert sha(SOC/"tail.npz")==read(SOC/"tail.json")["data"]
    assert sha(Path(vl.__file__))==labels["code"]
    refs={k:sha(OUT/k) for k in ("../../value70-v3/roster.json","../../value70-v3/labels.json",
            "../../social70-v2/tail.npz","../../social70-v2/tail.json","../../social70-v2/control.json",
            "../../../../examples/wa_jepa_fusion/value70_labels.py",
            "../../../../examples/wa_jepa_fusion/failure70_branch.py")}
    digest=hashlib.sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest()
    groups=defaultdict(list)
    failures=[]
    from functools import lru_cache
    load=lru_cache(maxsize=3)(vl.load)
    for row in roster["samples"]:
        t=row["token"]
        f=V3/"training"/(t+".npz")
        assert sha(f)==labels["files"][t]
        with np.load(f,allow_pickle=False) as z:
            failed=z["metrics"][0,:4].min()<1.-1.e-10
        hist=load(row["file"])
        i=row["i"]
        if (i+18>=len(hist) or not hist[i+8]["roadblock_ids"] or
                not all(.4<(hist[j+1]["timestamp"]-hist[j]["timestamp"])*1.e-6<.55 for j in range(i,i+18))):
            assert not failed
            continue
        if failed:
            failures.append(row)
        else:
            groups[row["drive"]].append(row)
    assert len(failures)==41
    controls=[]
    for dr,rows in sorted(groups.items()):
        # Score every eligible held-out test scene, all 41 failures, and matched training controls.
        chosen=sorted(rows,key=lambda r:hashlib.sha256(("future70:"+r["token"]).encode()).digest())
        controls.extend(chosen if rows[0]["split"]=="test" else chosen[:8])
    result=sorted(failures,key=lambda r:(r["log"],r["i"]))+sorted(controls,key=lambda r:(r["log"],r["i"]))
    assert len(set(r["token"] for r in result))==len(result)
    return result,dict(refs=refs,id=digest,failed=[r["token"] for r in failures],
                       samples=[r["token"] for r in result],counts=dict(Counter(r["split"] for r in result)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    jobs,meta=schedule()
    print("schedule",meta["counts"],"failures",len(meta["failed"]),flush=True)
    tick=time.monotonic()
    errors=[]
    with ProcessPoolExecutor(max_workers=3,initializer=start) as pool:
        for j,(err,new) in enumerate(pool.map(run,[(r,meta["id"]) for r in jobs],chunksize=2),1):
            errors.append(err)
            if j in (1,41) or j%25==0 or j==len(jobs):
                print("simulated",j,len(jobs),max(errors),round(time.monotonic()-tick,2),flush=True)
    meta.update(error=max(errors),files={t:sha(OUT/(t+".npz")) for t in meta["samples"]})
    (OUT/"sealed.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
