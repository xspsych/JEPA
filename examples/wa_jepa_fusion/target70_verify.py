"""Independent scalar proof by exhaustive root enumeration and separable continuation maxima."""
from itertools import product
import math, json
from pathlib import Path
from peer_rank_paths import sha, read, LAB, groups

DEST=LAB/"target70-v1"


def best(group,legal,first,second,mix=0.):
    # mix=1 freezes all branch weights at A. This is a sensitivity test, not NAVSIM.
    a,b=group["pair"]
    rewards=group["root"]
    wx,wy=group["weights"]
    def options(t,active):
        return legal[t] if active else [0]
    vectors=[]
    for pair,(l,r) in zip(group["pairs"],group["children"],strict=True):
        choices=product(*(options(name,second) for name in pair))
        vectors.append([(l[u][v],r[u][v]) for u,v in choices])
    def solve(i,j):
        sx,sy=rewards[0][i][j],rewards[1][i][j]
        def branch(k):
            x=sx*((1-mix)*wx[i][k]+mix*wx[0][k])
            y=sy*((1-mix)*wy[j][k]+mix*wy[0][k])
            return max(x*u+y*v for u,v in vectors[k])
        return 50*math.fsum(map(branch,range(len(vectors))))
    return max(solve(i,j) for i,j in product(options(a,first),options(b,first)))


def rescore(g,policy,freeze_weights=False,freeze_scores=False):
    i,j=[policy[t] for t in g["pair"]]
    wx,wy=g["weights"]
    r,s=g["root"]
    p,q=(0,0) if freeze_scores else (i,j)
    x,y=(0,0) if freeze_weights else (i,j)
    values=[]
    for k,(left,right) in enumerate(g["pairs"]):
        a,b=policy[left],policy[right]
        l,h=g["children"][k]
        values.append(r[p][q]*wx[x][k]*l[a][b]+s[p][q]*wy[y][k]*h[a][b])
    return 50*math.fsum(values)


def verify(name):
    file=DEST/(name+"-tables.json")
    summary=read(DEST/(name+".json"))
    assert summary["tables"]==sha(file) and summary["bank"]==sha(DEST/"bank.json")
    tab=read(file)
    masks={}
    for t,values in tab["hard"].items():
        assert len(tab["ids"][t])==len(set(tab["ids"][t]))==len(values)
        assert all(len(v)==4 and all(math.isfinite(x) for x in v) for v in values)
        masks[t]=[i for i,v in enumerate(values) if all(x>=y-1.e-12 for x,y in zip(v,values[0]))]
    assert len(groups())==len(tab["groups"])==8
    checks=[]
    tokens=set()
    errors=[]
    for idx,g in enumerate(tab["groups"]):
        a,b=g["pair"]
        assert groups()[a,b]==list(map(tuple,g["pairs"]))
        here=[a,b]+[t for pair in g["pairs"] for t in pair]
        assert len(set(here))==len(here) and tokens.isdisjoint(here)
        tokens.update(here)
        for w in g["weights"]:
            assert all(min(row)>=0 and abs(math.fsum(row)-1.)<1.e-12 for row in w)
        out={}
        for arm in ("A","second","first","joint"):
            result=summary["results"][arm]
            rec=result["records"][idx]
            assert set(rec["policy"])==set(here)
            policy={t:tab["ids"][t].index(k) for t,k in rec["policy"].items()}
            active1=arm in ("first","joint")
            active2=arm in ("second","joint")
            assert all(k in masks[t] and (k==0 or (active1 if t in (a,b) else active2)) for t,k in policy.items())
            optimum=best(g,masks,active1,active2)
            witness=rescore(g,policy)
            errors.extend(abs(x-optimum) for x in [witness,rec["value"],result["measure"]["details"][idx]])
            out[arm]=optimum
        out["joint_A_weights"]=rescore(g,policy,True)
        out["joint_A_parent_scores"]=rescore(g,policy,False,True)
        out["optimal_A_weights"]=best(g,masks,True,True,1.)
        out["joint_25pct_A_weights"]=.75*out["joint"]+.25*out["joint_A_weights"]
        out["optimal_25pct_A_weights"]=best(g,masks,True,True,.25)
        switches=0
        for t,w in zip((a,b),g["weights"]):
            max_at=lambda row:max(range(len(row)),key=row.__getitem__)
            switches+=int(max_at(w[0])!=max_at(w[policy[t]]))
        out["switches"]=switches
        checks.append(out)
    assert tokens==set(masks)==set(tab["ids"]) and len(tokens)==218
    means={k:math.fsum(r[k] for r in checks)/len(checks) for k in checks[0] if k!="switches"}
    for a in ("A","second","first","joint"):
        errors.append(abs(means[a]-summary["results"][a]["measure"]["score"]))
    assert max(errors)<1.e-8
    print(name,means,"switches",sum(r["switches"] for r in checks),"error",max(errors))
    return dict(means=means,checks=checks,max_error=max(errors),tables=sha(file),summary=sha(DEST/(name+".json")))


if __name__=="__main__":
    result={name:verify(name) for name in ("joint","expanded")}
    result["source"]=sha(Path(__file__))
    (DEST/"verified.json").write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf-8")
