"""Compare matched encoder decisions and group-level effects from sealed evaluations."""
import csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
from query70_summary import confirm,pair
from query70_audit import enumerate_grid
import query70_audit as pilot
from encoder70_train import OUT, read, write, sha, refs, qd


def paired(a,b):
    if len(a)!=34 or len(b)!=34:
        raise ValueError("Two matched 34-group vectors required")
    result = pair(a,b)
    delta = np.array(result["groups"])
    idx = np.random.default_rng(7016).integers(len(delta),size=(20000,len(delta)))
    result.update(ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),
                  without_most_negative=float((delta.sum()-delta.min())/33.))
    return result


def verify_grid(path,rec,lock):
    z = qd.checked(path/"predicted.npz")
    rows = rec["rows"]
    assert list(z["token"])==list(rows)
    x = np.array([r["paths"] for r in rows.values()])
    checks = {}
    for name in rec["arms"]:
        target = [r["choices"][name]["action"] for r in rows.values()]
        if name=="combined_repair":
            np.testing.assert_array_equal(target,z["prior"])
            continue
        model,gate = rec["fixed"].get(name,(name,name))
        pick,m = enumerate_grid(x,z[model+"_now"],z[model+"_return"],lock["thresholds"][gate],z["prior"])
        np.testing.assert_array_equal(pick,target)
        err = float(abs(m-z[model+"_margin"]).max())
        assert err<1.e-9
        checks[name]=err
    return dict(n=len(rows),decisions=len(checks)*len(rows),max_error=max(checks.values()))


def main():
    sig = read(OUT/"signatures.json")
    assert all(sha(OUT/k)==v for k,v in sig.items())
    lock = read(OUT/"locked.json")
    assert lock["refs"]==refs() and lock["model"]==sha(OUT/"readouts.pkl")
    hold = read(OUT/"holdout.json")
    assert hold["locked"]==sha(OUT/"locked.json")
    main,original = confirm(OUT)
    panel,more = confirm(OUT/"panel")
    assert set(original["rows"]).isdisjoint(more["rows"])
    assert [len(x["rows"]) for x in (original,more)]==[708,294]
    checks = [verify_grid(path,i,lock) for path,i in ((OUT,original),(OUT/"panel",more))]
    with patch.object(pilot,"OUT",OUT):
        audit = pilot.diagnosis()
    write(OUT/"audit.json",dict(verification=checks,pilot=audit,archive=sha(pilot.ARCHIVE),signature=sha(OUT/"signatures.json")))
    groups,table,comparisons = {},{},{}
    for name in original["arms"]:
        a,b = (x["results"]["all"][name] for x in (main,panel))
        assert len(a["details"])==22 and len(b["details"])==12
        groups[name] = a["details"]+b["details"]
        model,gate = original["fixed"].get(name,(name,name))
        m = hold["arms"][model]
        table[name] = dict(first22=a["score"],next12=b["score"],hard=float(np.mean(groups[name])),
            regular=main["results"]["regular"][name]["score"],shard=main["results"]["shard"][name]["score"],
            full=a["hard_pass"]+b["hard_pass"],changes=len(a["changed"])+len(b["changed"]),
            first_changes=a["parents_changed"]+b["parents_changed"],threshold=lock["thresholds"][gate],
            **{k:m[k] for k in ("auroc","ap","risk_brier","false_reject","wrong_pass","mae","fixed_A","all_prefixes")})
    for name in table:
        comparisons[name] = {}
        for ref in ("baseline","wa_attention"):
            x,y = (z["comparisons"][name][ref] for z in (main,panel))
            c = paired(groups[name],groups[ref])
            lost = {k:len(v)+len(y["lost_by_metric"][k]) for k,v in x["lost_by_metric"].items()}
            c.update(metrics=lost,hard_losses=len(x["lost"]["all"])+len(y["lost"]["all"]),
                     ordinary_losses=len(x["lost"]["regular"])+len(x["lost"]["shard"]),
                     ordinary_delta=x["ordinary_delta"],original=x["delta"],additional=y["delta"])
            comparisons[name][ref]=c
        row = table[name]
        base = comparisons[name]["baseline"]
        row["lost_base"]=base["hard_losses"]
        row["lost_wa_attention"]=comparisons[name]["wa_attention"]["hard_losses"]
        row["passes"] = bool(not (base["hard_losses"] or base["ordinary_losses"]) and
                min(base["ordinary_delta"].values())>=-1.e-8 and base["delta"]>1.e-8)
    diagnostics = {k:paired(groups[k],groups[v]) for k,v in (
        ("dino_tree_mean","wa_tree_mean"),("dino_tree_1718","wa_tree_1718"),("dino_tree_1719","wa_tree_1719"),
        *[(f"attention_{s}",f"wa_attention_{s}") for s in (1717,1718,1719)])}
    with (OUT/"summary.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["arm",*table["baseline"]])
        writer.writeheader()
        for name,row in table.items():
            writer.writerow(dict(arm=name,**row))
            print(name,*(round(row[k],4) for k in ("hard","regular","shard","lost_base","lost_wa_attention")),flush=True)
    names = ("results.json","panel/results.json","audit.json","signatures.json","holdout.json","summary.csv","locked.json")
    write(OUT/"summary.json",dict(scores=table,comparisons=comparisons,diagnostics=diagnostics,groups=groups,
          source=sha(Path(__file__)),refs={n:sha(OUT/n) for n in names}))


if __name__=="__main__":
    main()
