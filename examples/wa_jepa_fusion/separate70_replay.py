"""Reproduce the supplementary policy from two frozen predictions, independently of the result labels."""
from pathlib import Path
import numpy as np
from separate70_train import OUT,sha,read,write
from query70_audit import enumerate_grid
from separate70_guard import ARMS


def add_if_safe(anchor,proposal,anchor_risk,proposal_risk):
    a,b=np.asarray(anchor),np.asarray(proposal)
    r,s=np.asarray(anchor_risk),np.asarray(proposal_risk)
    if a.ndim!=1 or a.shape!=b.shape or a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
        raise ValueError("Integer choices required")
    if r.shape!=s.shape or r.shape!=(len(a),25,4) or min(a.min(),b.min())<0 or max(a.max(),b.max())>=25:
        raise ValueError("Expected aligned 25-candidate and four-risk arrays")
    index=np.arange(len(a)),b
    pair=np.stack([r[index],s[index]],axis=-1)
    ok=np.isfinite(pair).all((1,2)) & (pair>=0).all((1,2)) & (pair<=.05).all((1,2))
    return np.where((a==0)&(b!=0)&ok,b,a)


def main():
    guard=OUT/"guard"
    lock=read(OUT/"locked.json")
    proposal_refs={}
    checks=[]
    changes=[]
    for tag in ("","panel"):
        source=OUT/tag
        d=guard/tag
        rec=read(d/"issued.json")
        assert all(sha(d/k)==v for k,v in rec["refs"].items())
        prior=read(source/"issued.json")
        with np.load(source/"predicted.npz") as z:
            assert list(z["token"])==list(rec["rows"])==list(prior["rows"])
            paths=np.array([v["paths"] for v in prior["rows"].values()])
            def choose(name):
                return enumerate_grid(paths,z[name+"_now"],z[name+"_return"],lock["thresholds"][name],z["prior"])[0]
            base=choose("baseline")
            old_r=z["baseline_now"][:,:,1:5]
            for name in ARMS:
                raw=choose(name)
                risk=z[name+"_now"][:,:,1:5]
                selected=add_if_safe(base,raw,old_r,risk)
                actual=np.asarray([v["choices"][name+"_guard"]["action"] for v in rec["rows"].values()])
                np.testing.assert_array_equal(selected,actual)
                keep=(base==0)&(raw!=0)
                checks.append(dict(panel=tag or "main",mode=name,n=len(base),eligible=int(keep.sum()),
                                   accepted=int((base!=selected).sum())))
                if name!="no_actors":
                    continue
                repeats=[choose(name+suffix) for suffix in ("_1718","_1719","_mean")]
                for i in np.flatnonzero(keep):
                    k=int(raw[i])
                    changes.append(dict(token=str(z["token"][i]),panel=prior["rows"][z["token"][i]]["panel"],
                        action=k,repeated=[int(v[i]) for v in repeats],old_risk=old_r[i,k].tolist(),
                        new_risk=risk[i,k].tolist(),accepted=bool(selected[i]==k)))
        for f in (d/"issued.json",source/"predicted.npz",source/"issued.json"):
            proposal_refs[f.relative_to(OUT).as_posix()]=sha(f)
    write(guard/"replay.json",dict(source=sha(Path(__file__)),refs=proposal_refs,checks=checks,
                                 proposal_review=changes,lock=sha(OUT/"locked.json")))
    print("checked",sum(c["n"] for c in checks),"eligible",len(changes),"passed",sum(c["accepted"] for c in changes))


if __name__=="__main__":
    main()
