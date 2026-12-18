"""Independent replay of all finite predictions and native scores."""
import csv
from pathlib import Path
import numpy as np
from failure70_issue import OUT,ARCHIVE,CONTROLS,ARMS,CORE,FIXED,read,write,checked,sha,fw
from encoder70_summary import paired
from query70_summary import confirm

ANCHOR="history"


def replay(folder,rows,tag):
    previous=read(ARCHIVE/tag/"issued.json")
    pred=checked(folder/"predicted.npz")
    assert list(rows)==list(pred["token"])==list(previous["rows"])
    paths=np.array([r["paths"] for r in rows.values()])
    chosen={k:np.array([r["choices"][k]["action"] for r in previous["rows"].values()]) for k in CONTROLS}
    actions=dict(chosen)
    cuts=read(OUT/"locked.json")["cuts"]
    n=len(rows)
    risk=pred["risk"]
    dist=np.sqrt(np.square(paths[...,:2]-paths[:,:1,:,:2]).sum(-1))
    cost=.006*dist.mean(2)+.004*dist[:,:,-1]
    for name in (*ARMS,*FIXED):
        m=FIXED.get(name,name)
        cut=cuts["cf"] if name in FIXED else cuts[m]
        u=pred[m+"_joint"]-cost[:,:,None]
        u[:,1:]=np.where((risk[:,1:].max(2)<=.05)[:,:,None],u[:,1:],-np.inf)
        flat=u.reshape(n,150)
        best=flat.argmax(1)//6
        margin=flat.max(1)-u[:,0].max(1)
        picked=np.where(margin>cut,best,0)
        for suffix,reference in (("","history"),("_plus","fpd_1718")):
            if suffix and name not in CORE:
                continue
            anchor=chosen[reference]
            actions[name+suffix]=np.where(anchor,anchor,picked)
    if tag:
        actions["combined_repair"]=pred["prior"]
    assert set(actions)==set(next(iter(rows.values()))["choices"])
    changes={}
    for k,a in actions.items():
        guard=chosen["fpd_1718" if k.endswith("_plus") else ANCHOR]
        np.testing.assert_array_equal(a,[r["choices"][k]["action"] for r in rows.values()])
        changes[k]=[dict(token=str(pred["token"][j]),panel=rows[pred["token"][j]]["panel"],
                         before=int(guard[j]),action=int(a[j])) for j in np.where(a!=guard)[0]]
    return len(actions)*len(rows),changes


def main():
    root=OUT
    assert all(sha(root/k)==h for k,h in read(root/"signatures.json").items())
    data=[]
    edits={}
    refs=["signatures.json","locked.json","test.json","fitting.json"]
    count=0
    for tag in ("","panel"):
        folder=root/tag
        report,issue=confirm(folder)
        assert report["failure_source"]==sha(Path(__file__).with_name("failure70_score.py"))
        assert len(issue["rows"])==(294 if tag else 708)
        total,changed=replay(folder,issue["rows"],tag)
        count+=total
        for name,deltas in changed.items():
            edits.setdefault(name,[]).extend(deltas)
        refs.extend((Path(tag)/f).as_posix() for f in ("results.json","groups.csv","issued.json"))
        refs.append((Path(tag)/"predicted.npz").as_posix())
        data.append((report,issue))
    (a,i),(b,j)=data
    assert set(i["rows"]).isdisjoint(j["rows"])
    assert set(j["arms"])==set(i["arms"])|{"combined_repair"}
    groups={k:a["results"]["all"][k]["details"]+b["results"]["all"][k]["details"] for k in i["arms"]}
    scores={}
    paired_results={}
    for k,g in groups.items():
        metrics={}
        for ref in CONTROLS:
            p=paired(g,groups[ref])
            x,y=[u["comparisons"][k][ref] for u in (a,b)]
            bad={n:x["lost_by_metric"][n]+y["lost_by_metric"][n] for n in x["lost_by_metric"]}
            loss=sum(len(v["lost"]["all"]) for v in (x,y))
            assert loss==len(set(t for vs in bad.values() for t in vs))
            other=len(x["lost"]["regular"])+len(x["lost"]["shard"])
            metrics[ref]=dict(**p,hard_loss=loss,other_loss=other,hard_metrics=bad,
                    ordinary_windows=x["lost_by_panel"],ordinary_delta=x["ordinary_delta"],ordinary_soft_delta=x["ordinary_soft_delta"])
        paired_results[k]=metrics
        against="fpd_1718" if k.endswith("_plus") else ANCHOR
        p=metrics[against]
        val=[v["results"]["all"][k] for v in (a,b)]
        scores[k]=dict(reference=against,first22=val[0]["score"],next12=val[1]["score"],hard=float(np.mean(g)),
            regular=a["results"]["regular"][k]["score"],shard=a["results"]["shard"][k]["score"],
            hard_loss=p["hard_loss"],ordinary_loss=p["other_loss"],hard_changes=sum(e["panel"]=="hard" for e in edits[k]),
            ordinary_changes=sum(e["panel"]!="hard" for e in edits[k]),full=sum(s["hard_pass"] for s in val),
            delta=p["delta"],wins=p["wins"],ties=p["ties"],losses=p["losses"],loo=p["loo"],
            lo=p["ci95"][0],hi=p["ci95"][1],passes=bool(p["delta"]>1.e-8 and not (p["hard_loss"] or p["other_loss"])
            and min(p["ordinary_delta"].values())>=-1.e-8))
    assert abs(scores[ANCHOR]["hard"]-40.47848612346185)<1.e-9
    for ref in CONTROLS:
        old=read(ARCHIVE/"summary.json")["scores"][ref]
        for k in ("first22","next12","hard","regular","shard","full"):
            assert abs(old[k]-scores[ref][k])<1.e-9
    with (root/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        csvout=csv.DictWriter(f,fieldnames=["arm",*scores[ANCHOR]])
        csvout.writeheader()
        for k,v in scores.items():
            csvout.writerow(dict(arm=k,**v))
    gate={}
    for k in i["gate"]:
        assert i["gate"][k]["threshold"]==j["gate"][k]["threshold"]
        gate[k]={name:(v if name=="threshold" else int(v+j["gate"][k][name])) for name,v in i["gate"][k].items()}
        assert gate[k]["added"]==len(edits[k])
    write(root/"summary.json",dict(source=sha(Path(__file__)),checks=count,scores=scores,comparisons=paired_results,
          gate=gate,edits=edits,refs={f:sha(root/f) for f in [*refs,"summary.csv"]}))
    print(count,"decisions verified, passing",[(k,v["hard"]) for k,v in scores.items() if v["passes"]])


if __name__=="__main__":
    main()
