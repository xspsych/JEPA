"""Post-hoc four-camera diagnosis from frozen predictions. Does not run a model."""
import json
from pathlib import Path
import numpy as np
import gsroad_eval as ev

OUT=ev.OUT
ROOT=OUT.parents[2]
CODE=Path(__file__).resolve().parent
ARMS=("A","B","C","iso")


def read(p):
    return json.loads(p.read_bytes())


def write_checked(p,payload):
    if p.exists():
        assert p.read_bytes()==payload,p
    else:
        with p.open("xb") as f:
            f.write(payload)


def main():
    ev.self_test()
    source=dict(code=CODE/"gsroad_train.py",projected=OUT/"projected.json",inputs=OUT/"inputs.npz",
                labels=OUT/"labels_wide.json",roster=OUT/"roster.json",protocol=OUT/"PROTOCOL.md",
                supplement=OUT/"EIGHT.md")
    refs={k:ev.sha(f) for k,f in source.items()}
    meta=read(source["projected"])
    assert meta["module"]==ev.sha(ROOT/"qinmeng_worldmodel/gaussian_road.py")
    assert meta["source"]==ev.sha(CODE/"gsroad_project.py")
    label=read(source["labels"])
    assert label["data"]==ev.sha(OUT/"labels_wide.npz")
    assert meta["origin"]==label["sdf"]["origin_m"] and meta["spacing"]==label["sdf"]["spacing_m"]
    rows=read(source["roster"])["rows"]
    tokens=[r["token"] for r in rows]
    split=np.asarray([r["split"] for r in rows])
    drive=np.asarray([r["drive"] for r in rows])
    assert len(set(tokens))==len(tokens)==1149
    assert [int((split==s).sum()) for s in ev.SPLITS]==[791,175,183]
    assert [len(set(drive[split==s])) for s in ev.SPLITS]==[13,3,3] and len(set(drive))==19
    with np.load(source["inputs"]) as obs,np.load(OUT/"labels_wide.npz") as y:
        for z in (obs,y):
            np.testing.assert_array_equal(z["token"],tokens)
        coords=obs["xy"]
        sample=ev.Sample(coords,meta["origin"],meta["spacing"],tuple(meta["shape"]))
        assert sample.inside.all()
        distance=y["distance"]
        fail=y["hard"][:,:,1]<1.-1.e-10
        truth=y["sdf"]
        limits=ev.sampling_limits(distance,y["raw_dac"],fail,split)
    assert truth.shape==sample.shape and fail.shape==(len(rows),25)
    results={}
    verified={}
    extra={}
    folds=None
    for k in (*ARMS,ev.GRID):
        if k==ev.GRID:
            inputs={k:(truth,truth)}
        else:
            f=OUT/"trained"/(k+".json")
            cfg=read(f)
            if folds is None:
                folds=cfg["oof"]
            assert folds==cfg["oof"] and cfg["refs"]==refs
            assert cfg["seeds"]==[731,732] and cfg["steps"]==220
            assert len(cfg["weights"])==8 and all(ev.sha(f.parent/p)==h for p,h in cfg["weights"].items())
            assert cfg["data"]==ev.sha(f.with_suffix(".npz"))
            verified[k]=ev.sha(f)
            with np.load(f.with_suffix(".npz")) as z:
                np.testing.assert_array_equal(z["token"],tokens)
                inputs={k:(z["sdf"],z["logit"])}
        results.update(ev.summarize(inputs,sample,distance,fail,split,drive))
        row=results[k]["splits"]["test"]
        assert row["candidates"]["out_of_grid"]==0
        tp,fp=[row["candidates"][i] for i in ("tp","fp")]
        print(k,"MAE BAcc AUC",*(round(row[i],5) for i in ("band_mae_m","band_bacc","auc")),
              "TP FP",tp,fp,"orig",row["original"]["tp"],row["original"]["fp"])
        # Retrospective common FPR diagnostic, never used to set a policy.
        risk=-sample(inputs[k][1]).min(axis=(2,3))
        extra[k]={}
        for sub in ("fit","test"):
            mask=split==sub
            r=risk[mask]
            y=fail[mask]
            cut=ev.threshold(r[~y])
            extra[k][sub]=ev.alerts(y,r,np.ones_like(y),cut)
        del inputs
    fitids=[d for fold in folds for d in fold]
    assert set(fitids)==set(drive[split=="fit"]) and len(fitids)==13
    csv=ev.csv_report(results)
    dst=OUT/"four_view"
    dst.mkdir(exist_ok=True)
    write_checked(dst/"metrics.csv",csv)
    doc=dict(arms=results,paired=ev.differences(results),sampling=limits,
             same_candidate_fpr_budget_diagnostic=extra,
             source=ev.sha(Path(__file__)),metrics=ev.sha(Path(ev.__file__)),refs=refs,verified=verified,
             csv=ev.sha(dst/"metrics.csv"),scope="No inference or fitting. Primary cut calibrated per model on compliant originals only. "
             "Separate candidate-budget table uses outcome labels on the reported split for a descriptive comparison only.")
    write_checked(dst/"report.json",(json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
