"""Only after all plans are signed, compare native performance and known repair opportunities."""
from pathlib import Path
import csv
import numpy as np
from mem70_train import OUT,BASE,read,save,sha,mw,digest,verify
from roadfix_report import comparison
from roadfix_audit import load_native
from roadmargin_issue import align


def scored(folder):
    r=read(folder/"results.json")
    assert r["issued"]==sha(folder/"issued.json") and r["groups_csv"]==sha(folder/"groups.csv")
    assert r["mem70_source"]==sha(Path(__file__).with_name("mem70_score.py"))
    assert r["mem70_arms"]==list(mw.POLICY) and r["mem70_reference"]=="cf"
    verify({str(folder/k):h for k,h in read(folder/"issued.json")["refs"].items()})
    return r


def load():
    main,panel=map(scored,(OUT,OUT/"panel"))
    metrics={k:comparison(main,panel,k) for k in ("cf",*mw.POLICY)}
    rows={}
    banks=[]
    for folder in (OUT,OUT/"panel"):
        d=read(folder/"issued.json")
        with np.load(folder/"predicted.npz") as z:
            np.testing.assert_array_equal(z["token"],list(d["rows"]))
            banks.append({k:z[k] for k in z.files})
        assert not set(rows).intersection(d["rows"])
        rows.update(d["rows"])
    for k,item in metrics.items():
        changes=[dict(token=t,action=row["choices"][k]["action"],panel=row["panel"],stage=row["stage"])
                 for t,row in rows.items() if row["choices"][k]["action"]!=row["choices"]["cf"]["action"]]
        item["changes"]=changes
        item["hard_changes"]=sum(1 for x in changes if x["panel"]=="hard")
        item["ordinary_changes"]=len(changes)-item["hard_changes"]
    return metrics,{k:np.concatenate([b[k] for b in banks]) for k in banks[0]},rows


def diagnose(bank,rows,lock):
    token,stage,hard,repaired,files=load_native()
    ix=align(bank["token"],token)
    assert bank["complete"][ix].all() and not bank["cf"][ix].any()
    ok=(hard[:,1:]>=1.-1.e-10).all(2)
    assert ok.any(1).sum()==73 and ok.sum()==458
    stats={}
    for k in mw.POLICY:
        allowed=bank[k+"_allowed"][ix,1:]
        feasible=allowed&ok
        net=bank[k+"_utility"][ix,1:]
        requested=net>lock["cuts"][k]
        chosen=np.array([rows[t]["choices"][k]["action"] for t in token])[:,None]==np.arange(1,25)
        old=bank[k+"_old"][ix,None]==np.arange(1,25)
        cases={}
        for name,mask in dict(acceptable=feasible,acceptable_parents=feasible&(stage[:,None]==0),
                any_positive=feasible&(net>0.),crossed=feasible&requested,picked=ok&chosen,old_cut=ok&old,
                allowed_failed=allowed&~ok,acceptable_no_endpoint_retry=feasible&~repaired).items():
            cases[name]=dict(windows=int(mask.any(1).sum()),actions=int(mask.sum()))
        cases["max_eligible_repair_gain"]=float(net[feasible].max()) if feasible.any() else None
        cases["threshold"]=lock["cuts"][k]
        stats[k]=cases
    return stats,files


def run():
    checks=read(OUT/"decisions_check.json")
    assert checks["signatures"]==sha(OUT/"signatures.json")
    assert checks["mismatches"]==0 and checks["checks"]==6012
    verify(read(OUT/"signatures.json"))
    verify(read(OUT/"locked.json")["refs"])
    scores,bank,rows=load()
    opportunities,files=diagnose(bank,rows,read(OUT/"locked.json"))
    assert len(rows)==1002
    tab=OUT/"scores.csv"
    with tab.open("x",encoding="utf-8",newline="") as f:
        fields=("first22","next12","hard","delta","regular","shard","full","hard_changes","ordinary_changes")
        w=csv.writer(f)
        w.writerow(["arm",*fields,"lost_hard","lost_ordinary","feasible_repairs","chosen_repairs"])
        for k,v in scores.items():
            case=opportunities.get(k)
            w.writerow([k,*[v[m] for m in fields],len(v.get("lost_hard",[])),len(v.get("lost_ordinary",[])),
                        case["acceptable"]["windows"] if case else "",case["picked"]["windows"] if case else ""])
    links=[OUT/k for k in ("decisions_check.json","results.json","panel/results.json","scores.csv",
                            "signatures.json","eval.json","placebo.json")]
    report=dict(scores=scores,repair_opportunities=opportunities,refs=digest(links+files+
        [Path(__file__).with_name(n+".py") for n in ("roadfix_report","roadfix_audit")]),source=sha(Path(__file__)))
    save(OUT/"summary.json",report)
    print(scores["B8_memory"])
    print({k:[v["acceptable"]["windows"],v["any_positive"]["windows"],v["picked"]["windows"],
              round(v["max_eligible_repair_gain"],5)] for k,v in opportunities.items()})


if __name__=="__main__":
    run()
