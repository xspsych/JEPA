"""Read-only check of state probes, the independent native audit and paired score bounds."""
from pathlib import Path
import csv
import numpy as np
from suff70_data import OUT,LAB,FX,sha,read,load,TASKS,SIZES,get_rows,labels,BLOCKS
from suff70_eval import scores,summary

ROOT=LAB.parents[1]


def verify(folder,refs):
    for k,v in refs.items():
        assert sha(folder/k)==v,k


def state_checks():
    tokens,part,drive=get_rows()
    target,keep=labels(tokens)
    use=part=="test"
    assert len(np.unique(drive[use]))==3 and int(use.sum())==183
    a=read(OUT/"summary.json")
    assert sha(OUT/"metrics.csv")==a["csv"]
    assert sha(OUT/"predictions.json")==a["predictions"]
    assert sha(Path(__file__).with_name("suff70_eval.py"))==a["source"]
    for name,suffix in (("history","history"),("inputs","inputs"),("predictions","probe"),
                         ("augment","augment"),("sensitivity","sensitivity")):
        r=read(OUT/(name+".json"))
        assert sha(Path(__file__).with_name("suff70_"+suffix+".py"))==r["source"]
        assert sha(OUT/(name+".npz"))==r["data"]
    verify(ROOT,read(OUT/"predictions.json")["refs"])
    assert read(OUT/"augment.json")["primary"]==a["predictions"]
    assert read(OUT/"sensitivity.json")["reference"]==sha(OUT/"summary.json")
    with load(OUT/"predictions.npz") as z:
        np.testing.assert_array_equal(z["token"],tokens[use])
        np.testing.assert_array_equal(z["target"],target[use])
        np.testing.assert_array_equal(z["mask"],keep[use])
        assert np.all(z["permutation"]!=tokens)
        for d in np.unique(drive):
            mask=drive==d
            assert set(z["permutation"][mask])==set(tokens[mask])
        for k in BLOCKS:
            pred=z[k].astype(float).mean(0)
            v=scores(pred,z["target"],z["mask"])
            linear=scores(z[k+"_ridge"],z["target"],z["mask"])
            mean=summary(np.concatenate([v,linear[...,1:]],2),drive[use])[0]
            for j,task in enumerate(TASKS):
                np.testing.assert_allclose(mean[j],[a["mean"][k][task][m] for m in ("nll","brier","ridge_brier")])
    with load(OUT/"augment.npz") as z:
        meta=read(OUT/"augment.json")
        for k,r in meta["arms"].items():
            v=scores(z[k].astype(float).mean(0),target[use],keep[use])
            np.testing.assert_allclose(summary(v,drive[use])[0],r["mean"])
    with load(OUT/"sensitivity.npz") as z:
        meta=read(OUT/"sensitivity.json")
        for k in (*BLOCKS,"prior","uniform"):
            for split in ("test","cal","six"):
                m=(part==split) if split!="six" else (part!="fit")
                ix=m[part!="fit"]
                np.testing.assert_array_equal(tokens[m],z["token"][ix])
                v=scores(z[k][ix],target[m],keep[m])
                np.testing.assert_allclose(summary(v,drive[m])[0],meta[split][k]["equal_drive"])


def native_checks():
    for name in ("signatures","locked","summary","audit","bound"):
        r=read(FX/(name+".json"))
        verify(ROOT if name=="bound" else FX,r if name=="signatures" else r["refs"])
    r=read(FX/"summary.json")
    b=read(FX/"bound.json")
    assert b["native_mapping_checks"]==310
    assert len(r["locked"])==len(r["fixed"])==9
    assert abs(b["baseline"]["cf"]-r["reference"]["hard"])<1.e-10
    for setting in ("locked","fixed"):
        for k,entry in r[setting].items():
            prefix=FX if setting=="locked" else FX/"fixed"
            def groups(folder):
                with (folder/"groups.csv").open(encoding="utf-8-sig",newline="") as f:
                    return [float(row[k]) for row in csv.DictReader(f)]
            scores34=groups(prefix)+groups(FX/"panel")
            assert len(scores34)==34 and abs(float(np.mean(scores34))-entry["hard"])<1.e-9
    total=[]
    for folder in (FX,FX/"complement"):
        r=read(folder/"native.json")
        assert r["data"]==sha(folder/"native.csv") and r["targets"]==sha(folder/"targets.json")
        total.extend(list(csv.DictReader((folder/"native.csv").read_text().splitlines())))
    assert len(total)==3504 and len({(r["token"],r["action"]) for r in total})==3504
    safe=[v["token"] for v in total if all(float(v[k])>=1.-1.e-10 for k in r["keys"])]
    assert len(safe)==b["passing_alternatives"] and len(set(safe))==b["repairable"]


if __name__=="__main__":
    state_checks()
    native_checks()
    print("Verified all probe scores, history alignment, 3504 alternatives and 18 paired Hard scores.")
