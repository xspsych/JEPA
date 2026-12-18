"""Reconstruct the complete matched 22 groups and decompose their realized scores."""
from collections import Counter
from itertools import permutations
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from failure70_score import HISTORY, OUT as QM
from query70_score import scoring, HISTORY as PREVIOUS
from peer_rank_paths import LAB, ROOT, sha, read, checksum
from distill70_reference import save, DEST as REF
from distill70_reference_audit import load

OUT=LAB/"gap70-v1"
HARD=scoring.native.panel.HARD_KEYS
SOFT=scoring.native.panel.SOFT


def products(x):
    hard=math.prod(x[k] for k in HARD)
    soft=sum(x[k]*w for k,w in zip(SOFT,(5,5,2,2,2),strict=True))/16.
    assert abs(x["score"]-hard*soft)<1.e-8
    return hard,soft


def score_parts(a,b,scale,d,prefix):
    h,s=products(a)
    j,r=products(b)
    d[prefix+"_hard"]+=scale*(j-h)*(s+r)/2
    d[prefix+"_soft"]+=scale*(r-s)*(h+j)/2
    # Average all 4! orders within the hard product to share overlap exactly.
    if any(a[k]!=b[k] for k in HARD):
        for order in permutations(HARD):
            v={k:a[k] for k in HARD}
            prev=h
            for key in order:
                v[key]=b[key]
                cur=math.prod(v.values())
                d["metric_"+key]+=scale*(cur-prev)*(s+r)/(2*24)
                prev=cur
    for key,w in zip(SOFT,(5,5,2,2,2),strict=True):
        d["metric_"+key]+=scale*(h+j)*(b[key]-a[key])*w/32.
    val=scale*(b["score"]-a["score"])
    key="positive"
    if a["score"]==0<b["score"]:
        key="recovered"
        zeros=[m for m in HARD if a[m]==0]
        d[prefix+"_cause_"+"+".join(zeros)]+=val
    elif b["score"]==0<a["score"]:
        key="lost"
    d[prefix+"_"+key]+=val
    d[prefix]+=val
    return val


def compare(q,f,groups,baseline,release,flags):
    details=[]
    windows={}
    for i,(roots,pairs) in enumerate(groups.items()):
        d=Counter()
        for t,kids in zip(roots,zip(*pairs,strict=True),strict=True):
            def partial(data):
                assert abs(math.fsum(data[k]["weight"] for k in kids)-1)<1.e-8
                return data[t]["score"],math.fsum(data[k]["weight"]*data[k]["score"] for k in kids)
            x,s=partial(q)
            y,r=partial(f)
            d["cf"]+=50*x*s
            d["fpd"]+=50*y*r
            val=score_parts(q[t],f[t],25*(s+r),d,"first")
            windows[t]=dict(group=i,stage=0,score_delta=val,tail_q=s,tail_f=r)
            for k in kids:
                a,b=q[k],f[k]
                w=12.5*(x+y)*(b["weight"]-a["weight"])*(a["score"]+b["score"])
                d["weight"]+=w
                v=score_parts(a,b,12.5*(x+y)*(a["weight"]+b["weight"]),d,"next")
                windows[k]=dict(parent=t,group=i,stage=1,score_delta=v,weight_delta=w)
        d["gap"]=d["fpd"]-d["cf"]
        assert abs(d["cf"]-baseline["details"][i])<1.e-8
        assert abs(d["fpd"]-release["details"][i])<1.e-8
        assert abs(d["first"]+d["weight"]+d["next"]-d["gap"])<1.e-8
        assert abs(sum(d["metric_"+m] for m in (*HARD,*SOFT))+d["weight"]-d["gap"])<1.e-8
        for k in ("first","next"):
            assert abs(d[k+"_hard"]+d[k+"_soft"]-d[k])<1.e-8
        details.append(d)
    assert set(windows)==q.keys()==f.keys()
    avg={k:mean(v[k] for v in details) for k in sorted(set().union(*details))}
    gaps=[d["gap"] for d in details]
    clean=[d for (roots,pairs),d in zip(groups.items(),details,strict=True)
           if flags.isdisjoint(t for pair in (roots,*pairs) for t in pair)]
    paired=dict(wins=sum(v>1.e-8 for v in gaps),losses=sum(v< -1.e-8 for v in gaps),
                min_leave_one_out=(sum(gaps)-max(gaps))/(len(gaps)-1),
                excluding_numeric_repairs=dict(n=len(clean),gap=mean(d["gap"] for d in clean) if clean else None))
    return avg,details,windows,paired


def measure(q,f,ts):
    info=dict(count=len(ts))
    for name,x in (("cf",q),("fpd",f)):
        info[name]=dict(full=sum(min(x[t][k] for k in HARD)>=1.-1.e-10 for t in ts),
            zero=sum(x[t]["score"]==0 for t in ts),raw_score=100*mean(x[t]["score"] for t in ts),
            failed={k:sum(x[t][k]<1.-1.e-10 for t in ts) for k in HARD},
            soft={k:100*mean(x[t][k] for t in ts) for k in SOFT})
    info["fpd_recovers"]=sum(q[t]["score"]==0<f[t]["score"] for t in ts)
    info["fpd_loses"]=sum(f[t]["score"]==0<q[t]["score"] for t in ts)
    info["hard_worse"]=sum(any(f[t][k]<q[t][k]-1.e-10 for k in HARD) for t in ts)
    return info


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ref=read(REF/"results.json")
    assert all(sha(REF/k)==v for k,v in ref["sources"].items())
    seal=read(QM/"MANIFEST.json")
    for path in ("results.json","issued.json","predicted.npz"):
        assert seal[(QM/path).relative_to(ROOT).as_posix()]==sha(QM/path)
    issued=read(QM/"issued.json")
    stats=read(QM/"results.json")
    assert stats["issued"]==sha(QM/"issued.json")
    baseline=stats["results"]["all"]["cf"]
    release=ref["results"]["all"]["FPD"]
    native=scoring.native
    parts,paths=native.groups_and_paths(issued["rows"])
    groups=parts["all"]
    rows={t:v for t,v in issued["rows"].items() if v["panel"]=="hard"}
    assert len(groups)==22 and len(rows)==550
    native.initialize()
    panel,ns=native.panel,scoring.ns
    panel.nav,panel.official,panel.sample=ns.nav,ns.official,ns.simulator.proposal_sampling
    data={}
    counts=Counter()
    with patch.object(scoring,"HISTORY",(*HISTORY,*PREVIOUS)),patch.object(native,"DEST",QM):
        for t,r in rows.items():
            k=r["choices"]["cf"]["action"]
            digest=checksum(r["paths"][k]) if k else r["source"]
            hit=scoring.hard_row(t,k,r["stage"],digest,paths[t],counts)
            assert hit is not None,(t,k)
            data[t]=[hit]
    with patch.object(panel,"groups",return_value=groups):
        score,table,_=panel.evaluate_hard(data,{})
    assert abs(score-baseline["score"])<1.e-8
    cols=["score","weight",*HARD,*SOFT]
    q=table[cols].to_dict(orient="index")
    f=load("FPD")
    flags=set(ref["endpoint_repairs"])|set(baseline.get("endpoint_repairs",[]))
    avg,per,trace,paired=compare(q,f,groups,baseline,release,flags)
    stage={k:measure(q,f,[t for t in rows if rows[t]["stage"]==i])
           for i,k in enumerate(("first","next"))}
    stage["all"]=measure(q,f,list(rows))
    assert stage["all"]["cf"]["full"]==baseline["hard_pass"]
    assert stage["all"]["fpd"]["full"]==release["hard_pass"]
    table[cols].to_csv(OUT/"qm.csv")
    print("decomposed",avg,paired,flush=True)
    print(stage["all"],flush=True)
    save(OUT/"comparison.json",dict(source=sha(Path(__file__)),means=avg,paired=paired,groups=per,
        stage=stage,windows=trace,refs={k:sha(OUT/k) for k in ("qm.csv","../failure70-v1/issued.json",
        "../failure70-v1/results.json","../distill70-v6/reference/FPD.csv","../distill70-v6/reference/results.json")}))


if __name__=="__main__":
    main()
