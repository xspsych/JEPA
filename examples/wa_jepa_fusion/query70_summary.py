"""Aggregate equal-weight Hard groups only after native control and signature checks."""
import csv
from pathlib import Path
import numpy as np
from peer_rank_paths import LAB,read,sha

OUT=LAB/"query70-b"


def confirm(path):
    issue=read(path/"issued.json")
    result=read(path/"results.json")
    assert result["issued"]==sha(path/"issued.json") and sha(path/"groups.csv")==result["groups_csv"]
    assert all(sha(path/n)==h for n,h in issue["refs"].items())
    for label in ("all","regular","shard"):
        if label not in result["results"]:
            continue
        for a in issue["arms"]:
            record=result["results"][label][a]
            selected={t:r["choices"][a]["action"] for t,r in issue["rows"].items()
                      if r["panel"]==("hard" if label=="all" else label) and r["choices"][a]["action"]}
            assert selected==record["actions"]
            if label=="all":
                assert abs(np.mean(record["details"])-record["score"])<1.e-8
    return result,issue


def pair(values,other):
    x=np.asarray(values)-np.asarray(other)
    return dict(delta=float(x.mean()),wins=int((x>1.e-8).sum()),losses=int((x< -1.e-8).sum()),
        ties=int((abs(x)<=1.e-8).sum()),loo=float((x.sum()-x.max())/(len(x)-1)),groups=x.tolist())


def main():
    main,old=confirm(OUT)
    extra,added=confirm(OUT/"panel")
    assert set(old["rows"]).isdisjoint(added["rows"]) and len(old["rows"])==708 and len(added["rows"])==294
    audits=read(OUT/"audit.json")
    assert audits["signature"]==sha(OUT/"signatures.json")
    assert audits["checks"][0]["issued"]==main["issued"] and audits["checks"][1]["issued"]==extra["issued"]
    policies=("A","combined_repair",*old["arms"])
    table={}
    by_group={}
    for name in policies:
        a,b=[p["results"]["all"][name] for p in (main,extra)]
        assert len(a["details"])==22 and len(b["details"])==12
        by_group[name]=a["details"]+b["details"]
        table[name]=dict(original=a["score"],additional=b["score"],all=float(np.mean(by_group[name])),
            regular=main["results"]["regular"][name]["score"],shard=main["results"]["shard"][name]["score"],
            changed=len(a["changed"])+len(b["changed"]),first=a["parents_changed"]+b["parents_changed"],
            full=a["hard_pass"]+b["hard_pass"],tracked=(22*a["tracked_score"]+12*b["tracked_score"])/34.)
    for name in old["arms"]:
        for ref in ("A","combined_repair","baseline"):
            x,y=main["comparisons"][name][ref],extra["comparisons"][name][ref]
            loss={k:v for k,v in x["lost"].items()}
            loss["extra"]=y["lost"]["all"]
            comparison=pair(by_group[name],by_group[ref])
            comparison.update(original=x["delta"],additional=y["delta"],lost=loss,
                ordinary_delta=x["ordinary_delta"],ordinary_soft_delta=x["ordinary_soft_delta"],
                nonregression=not any(loss.values()) and bool(x["ordinary_ok"]))
            table[name][ref]=comparison
        r=table[name]["baseline"]
        table[name]["passes"]=all(table[name][ref]["nonregression"] for ref in ("A","combined_repair","baseline")) and (
            r["delta"]>1.e-8 and r["loo"]>1.e-8 and r["additional"]>1.e-8)
        if name in audits["diagnosis"]:
            info=audits["diagnosis"][name]
            table[name].update(verified=info["pilot"],misses=info["targeted"],reasons=info["reasons"])
    report=dict(scores=table,groups=by_group,attention_vs_pool=pair(by_group["attention"],by_group["pooled"]),
        attention_vs_shared=pair(by_group["attention"],by_group["shared"]),
        accepted=[k for k,v in table.items() if v.get("passes")],source=sha(Path(__file__)),
        refs={n:sha(OUT/n) for n in ("results.json","panel/results.json","holdout.json","audit.json","locked.json")})
    columns=("original","additional","all","regular","shard","changed","first","full","tracked")
    with (OUT/"summary.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["arm",*columns,"lost_vs_baseline","passes"])
        for name,v in table.items():
            lost=sum(map(len,v["baseline"]["lost"].values())) if "baseline" in v else ""
            writer.writerow([name,*(v[c] for c in columns),lost,v.get("passes","")])
            print(name,[round(v[c],5) for c in columns],lost)
    report["table"]=sha(OUT/"summary.csv")
    import json
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("accepted",report["accepted"])


if __name__=="__main__":
    main()
