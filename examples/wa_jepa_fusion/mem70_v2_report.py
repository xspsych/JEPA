"""Use the same post-signature score and attribution checks for both generations."""
from unittest.mock import patch
from pathlib import Path
import csv
import numpy as np
import mem70_report as old
import mem70_train as train
from mem70_train import read,sha,save,verify,digest,mw,OUT as FIRST

OUT=FIRST.parent/"mem70-v2"


def main():
    signed=read(OUT/"signatures.json")
    verify(signed)
    lock=read(OUT/"locked.json")
    verify(lock["refs"])
    checks=read(OUT/"decisions_check.json")
    assert checks["mismatches"]==0 and checks["checks"]==6012
    assert checks["signatures"]==sha(OUT/"signatures.json")
    verify(checks["refs"])
    with patch.object(old,"OUT",OUT):
        scores,bank,rows=old.load()
        result,files=old.diagnose(bank,rows,lock)
    with np.load(FIRST/"test.npz") as first,np.load(OUT/"test.npz") as second:
        for k in ("token","B8_static","C8_static"):
            np.testing.assert_array_equal(first[k],second[k])
    cases={}
    main_report=read(OUT/"results.json")
    extra=read(OUT/"panel/results.json")
    for k in mw.POLICY:
        c=scores[k]
        pair=[r["comparisons"][k]["cf"] for r in (main_report,extra)]
        groups=pair[0]["groups"]+pair[1]["groups"]
        assert len(groups)==34 and abs(np.mean(groups)-c["delta"])<1.e-10
        c["group_delta"]=groups
        c["wins"]=sum(float(v)>1.e-8 for v in groups)
        c["losses"]=sum(float(v)<-1.e-8 for v in groups)
        c["threshold"]=lock["cuts"][k]
        c["extra_delta"]=pair[1]["delta"]
        c["soft_pass"]=pair[0]["ordinary_soft_ok"]
        c["old_threshold_changes"]=int((bank[k+"_old"]!=bank["cf"]).sum())
        cases[k]=dict(repaired_by_metric={},changed_with_retry=[])
        for report in (main_report,extra):
            compare=report["results"]["all"]
            cf,model=compare["cf"],compare[k]
            changes={row["token"] for row in c["changes"]}
            cases[k]["changed_with_retry"].extend(sorted(changes&set(model.get("endpoint_repairs",[]))))
            for metric,old_values in cf["violations"].items():
                revised=model["violations"][metric]
                # Recover improvements vs cf via transitions from the common A reference.
                helped=((set(revised["gained"])-set(old_values["gained"]))|
                        (set(old_values["lost"])-set(revised["lost"])))
                cases[k]["repaired_by_metric"].setdefault(metric,[]).extend(sorted(helped))
    names=["first22","next12","hard","delta","without_best","regular","shard","full","hard_changes","ordinary_changes"]
    table=OUT/"scores.csv"
    with table.open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["arm",*names,"lost_hard","lost_ordinary","feasible_repairs","chosen_repairs"])
        for k,v in scores.items():
            opt=result.get(k)
            w.writerow([k,*[v[s] for s in names],len(v.get("lost_hard",[])),len(v.get("lost_ordinary",[])),
                        opt["acceptable"]["windows"] if opt else "",opt["picked"]["windows"] if opt else ""])
    files.extend([OUT/k for k in ("signatures.json","eval.json","decisions_check.json","results.json","panel/results.json",
                                 "scores.csv","groups.csv","panel/groups.csv")])
    files.extend([Path(old.__file__),Path(__file__).with_name("mem70_v2_score.py")])
    save(OUT/"summary.json",dict(source=sha(Path(__file__)),refs=digest(files),scores=scores,
              repair_opportunities=result,cases=cases))
    print(table.read_text())
    print(cases["C8_memory"])


if __name__=="__main__":
    with patch.object(train,"OUT",OUT):
        main()
