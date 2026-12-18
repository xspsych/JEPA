"""Verify model replay and enumerate the finite action pair grid without the planner."""
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from query70_issue import setup,calculate,read,sha,OUT,PRIOR,write,checked
from query70_data import tq
from unittest.mock import patch

ARCHIVE=PRIOR.parents[2]/"refine-logs/wa-jepa-qinmeng/navhard-recovery/fpd-gap-audit/matched22.json"


def enumerate_grid(x,now,tail,cut,prior):
    assert now.shape==(len(x),25,6) and tail.shape==(len(x),25,6)
    assert np.isfinite(tail).all() and np.isfinite(now).all()
    assert (tail<=now[:,:,:1]+1.e-6).all()
    gap=np.linalg.norm(x[..., :2]-x[:, :1, :, :2],axis=-1)
    price=.006*gap.mean(2)+.004*gap[:,:,-1]
    feasible=(now[:,:,1:5]<=.05).all(2)
    feasible[:,0]=True
    value=tail-price[...,None]
    value[~feasible]=-np.inf
    flat=value.reshape(len(x),150)
    margin=flat.max(1)-value[:,0].max(1)
    k=flat.argmax(1)//6
    return np.where(prior,prior,np.where(margin>cut,k,0)),margin


def verify(added,args):
    folder=OUT/"panel" if added else OUT
    rec=read(folder/"issued.json")
    assert all(sha(folder/f)==v for f,v in rec["refs"].items())
    saved=checked(folder/"predicted.npz")
    lock=args[3]
    assert rec["context"]==lock["context"]
    # Rebuild geometric biases using CPU accumulation for an independent order
    # of floating-point additions. Keep the stored arrays for exact enumeration.
    bias=tq.footprint_bias
    def cpu_bias(uv,mask):
        return bias(uv.cpu(),mask.cpu()).to(uv.device)
    with patch.object(tq,"footprint_bias",cpu_bias):
        rows,actions,again,_=calculate(added,*args)
    assert rows==rec["rows"] and set(saved)==set(again)
    numerical={}
    for key,value in again.items():
        if value.dtype.kind=="f":
            numerical[key]=float(abs(saved[key]-value).max())
            assert np.isfinite(numerical[key])
        else:
            np.testing.assert_array_equal(saved[key],value)
    paths=np.array([r["paths"] for r in rows.values()])
    max_error=0.
    checks={}
    for name,cut in lock["thresholds"].items():
        now,tail=saved[name+"_now"],saved[name+"_return"]
        k,margin=enumerate_grid(paths,now,tail,cut,saved["prior"])
        max_error=max(max_error,float(abs(margin-saved[name+"_margin"]).max()))
        np.testing.assert_array_equal(k,actions[name])
        common=enumerate_grid(paths,now,tail,lock["thresholds"]["baseline"],saved["prior"])[0]
        np.testing.assert_array_equal(common,saved[name+"_base_cut"])
        checks[name]=dict(changed=int((k!=0).sum()),different=int((k!=actions["baseline"]).sum()),
                          shared_cut_changes=int((common!=0).sum()))
    assert max_error<1.e-9
    np.testing.assert_array_equal(actions["extend"],np.where(actions["baseline"],actions["baseline"],actions["attention"]))
    return dict(n=len(rows),decisions=len(rows)*len(actions),pairs=len(rows)*150,arms=checks,
                error=max_error,replay_differences=numerical,issued=sha(folder/"issued.json"))


def diagnosis():
    # The otherwise inaccessible labels below are only read after both issues were written.
    r=read(OUT/"issued.json")["rows"]
    lock=read(OUT/"locked.json")
    d=checked(OUT/"predicted.npz")
    assert list(d["token"])==list(r)
    idx={t:i for i,t in enumerate(r)}
    path=PRIOR.parent/"recover70-v2/grids.json"
    assert sha(path)==read(path.parent/"oracle.json")["table"]
    g=read(path)
    base=read(ARCHIVE)
    misses=base["decisions"]["rows"]
    assert len(misses)==40
    assert all(r[t]["choices"]["baseline"]["action"]==v["chosen"] for t,v in misses.items())
    assert len(g["ids"])==218 and set(misses)<=set(g["ids"])
    report={}
    for mode,cut in lock["thresholds"].items():
        now=d[mode+"_now"]
        q=d[mode+"_return"].max(-1)
        counts=dict(pilot={},targeted={})
        window={}
        for t,ids in g["ids"].items():
            i=idx[t]
            a=np.array(ids)
            hard=np.array(g["hard"][t])
            risk=now[i,a,1:5]
            passed=risk.max(1)<=.05
            decline=(hard<hard[0]-1.e-10).any(1)
            full=hard.min(1)>=1.-1.e-10
            active=a!=0
            choice=r[t]["choices"][mode]["action"]
            path=np.asarray(r[t]["paths"])
            dist=np.linalg.norm(path[...,:2]-path[:1,:,:2],axis=-1)
            utility=q[i]-q[i,0]-.004*dist[:,-1]-.006*dist.mean(1)
            if t in misses:
                safe=a[full&passed]
                if not full.any():
                    reason="none_verified"
                elif not len(safe):
                    reason="filtered"
                elif choice in safe:
                    reason="chosen_full"
                elif utility[safe].max()<=0:
                    reason="nonpositive"
                elif utility[safe].max()<=cut:
                    reason="below_cut"
                else:
                    reason="other_selected"
                window[t]=dict(reason=reason,chosen=choice,passing=safe.tolist(),
                              known=bool(choice in ids),full=bool(choice in a[full]))
            for name in ("pilot","targeted"):
                if name=="targeted" and t not in misses:
                    continue
                row=counts[name]
                vals=dict(n=1,verified=int(active.sum()),valid=int((active&full).sum()),
                           blocked=int((active&full&~passed).sum()),harmful=int(decline.sum()),
                           wrongful=int((decline&passed).sum()),can_repair=int(bool(full.any()) and not full[0]),
                           available=int(bool((full&passed).any()) and not full[0]),
                           all_rejected=int(full.any() and not (full&passed).any()),
                           road_rejected=int(full.any() and (risk[full,1]>.05).all()),
                           chosen_full=int(choice in a[full] and not full[0]),outside=int(choice not in ids))
                for k,v in vals.items():
                    row[k]=row.get(k,0)+v
        counts["reasons"]={s:sum(w["reason"]==s for w in window.values()) for s in sorted({w["reason"] for w in window.values()})}
        counts["details"]=window
        report[mode]=counts
        print(mode,counts["targeted"],counts["reasons"],flush=True)
    assert report["baseline"]["targeted"]["all_rejected"]==22
    assert report["baseline"]["targeted"]["can_repair"]==35
    return report


def main():
    meta=read(OUT/"signatures.json")
    assert all(sha(OUT/f)==meta[k] for k,f in (("primary","issued.json"),("panel","panel/issued.json"),("locked","locked.json")))
    args=setup()
    details=[verify(m,args) for m in (False,True)]
    scores=diagnosis()
    write(OUT/"audit.json",dict(source=sha(Path(__file__)),signature=sha(OUT/"signatures.json"),
         previous=sha(ARCHIVE),checks=details,diagnosis=scores))
    print("verified",sum(v["decisions"] for v in details))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
