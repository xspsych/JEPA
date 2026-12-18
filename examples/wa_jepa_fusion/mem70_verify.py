"""Read-only recomputation of memory readout metrics, score tables and matched action sets."""
from pathlib import Path
import csv
import numpy as np
from mem70_train import get_rows,cohort,build_targets,mw,read,sha,OUT,BASE
from mem70_eval import score,loss

ROOT=Path(__file__).resolve().parents[2]
V1=OUT
V2=V1.parent/"mem70-v2"
SPEED=V1.parent/"mem70-speed"
VERSIONS=(V1,V2,SPEED)
checked={}


def check(folder,refs):
    for k,h in refs.items():
        path=(folder/k).resolve()
        if path not in checked:
            checked[path]=sha(path)
        assert checked[path]==h,str(path)


def scores(root):
    rows=list(csv.DictReader((root/"scores.csv").read_text().splitlines()))
    src=[root,root/"panel"]
    paired=[list(csv.DictReader((p/"groups.csv").read_text(encoding="utf-8-sig").splitlines())) for p in src]
    reports=[read(p/"results.json") for p in src]
    for folder,r in zip(src,reports,strict=True):
        check(folder,{"issued.json":r["issued"],"groups.csv":r["groups_csv"]})
    for row in rows:
        arm=row["arm"]
        actual=[float(g[arm]) for table in paired for g in table]
        assert len(actual)==34 and abs(float(np.mean(actual))-float(row["hard"]))<1.e-9
        assert sum(r["results"]["all"][arm]["hard_pass"] for r in reports)==int(row["full"])
        for k in ("regular","shard"):
            assert abs(float(row[k])-reports[0]["results"][k][arm]["score"])<1.e-9
        if arm!="cf":
            p,q=[r["comparisons"][arm]["cf"] for r in reports]
            hard_loss=sum(len(v["lost"]["all"]) for v in (p,q))
            ordinary=sum(len(p["lost"][k]) for k in ("regular","shard"))
            assert hard_loss==int(row.get("lost_hard",row.get("hard_loss")))
            assert ordinary==int(row.get("lost_ordinary",row.get("ordinary_loss")))
    return len(rows)-1


def main():
    tokens,part,drive=get_rows()
    test=part=="test"
    d=cohort("test")
    _,target,valid=build_targets(tokens,np.flatnonzero(test),d["hard"],d["q"])
    forecasts={}
    selected={}
    copies={}
    reference={}
    arm_count,decision_count,n=0,0,0
    for root in VERSIONS:
        check(root,read(root/"signatures.json"))
        for key in ("cache","locked","summary","eval","placebo","decisions_check"):
            r=read(root/(key+".json"))
            check(root,r["refs"])
        assert r["mismatches"]==0 and r["checks"]==6012
        decision_count+=r["checks"]
        e=read(root/"eval.json")
        with np.load(root/"test.npz") as z:
            np.testing.assert_array_equal(z["token"],tokens[test])
            for name,v in e["metrics"].items():
                p=z[name].astype(float).mean(0)
                metrics=score(loss(p,target,valid),drive[test])
                for field in ("nll","window_nll","brier","window_brier"):
                    np.testing.assert_allclose(metrics[field],v[field],atol=1.e-10)
                if name.endswith("_static"):
                    np.testing.assert_array_equal(reference.setdefault(name,p),p)
                n+=1
        arm_count+=scores(root)
        actions,old=[],[]
        for suffix in ("","panel"):
            rows=read(root/suffix/"issued.json")["rows"]
            with np.load(root/suffix/"predicted.npz") as z:
                np.testing.assert_array_equal(z["token"],list(rows))
                actions.extend([r["choices"]["C8_memory"]["action"] for r in rows.values()])
                old.extend(z["C8_memory_old"].tolist())
        assert len(actions)==1002
        selected[root]=np.asarray(actions)
        copies[root]=np.asarray(old)
    check(ROOT,read(V2/"identity.json")["refs"])
    check(V2,read(V2/"bench.json")["refs"])
    check(V1,read(V2/"calibration_check.json")["refs"])
    check(V2,{"speed_check.npz":read(V2/"speed_check.json")["data"]})
    x=V2/"threshold"
    for name in ("summary","trace"):
        check(x,read(x/(name+".json"))["refs"])
    arm_count+=scores(x)
    print("Verified",n,"forecasts,",arm_count,"policy scores,",decision_count,"decision records,",len(checked),"digests")
    for root in VERSIONS:
        print(root.name,"C8 at old cf threshold vs signed new association + old speed:",
              int((copies[root]!=selected[SPEED]).sum()),"differences")


if __name__=="__main__":
    main()
