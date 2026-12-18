"""Map labels are used only after model fitting. Matched false-alarm budgets are descriptive."""
from pathlib import Path
from roadmargin_issue import (BASE, OUT, GS, VIEWS, BANDS, read, sha, save, align, poses, verified,
                              np, rm, ev, decisions, evidence)


def diagnostic(y, risk):
    valid=np.isfinite(risk)
    assert valid.all()
    cut=ev.threshold(risk[~y])
    return dict(**ev.ranking(y,risk,valid),zero=ev.alerts(y,risk,valid,0.),
                matched=ev.alerts(y,risk,valid,cut),posthoc_cut=cut)


def bands(y,d):
    return {label:ev.alerts(y,-d,np.isfinite(d),-width) for label,width in
            (("0",0.), *[(k,v) for k,v in BANDS.items() if v is not None])}


def run():
    rows=read(GS/"roster.json")["rows"]
    evalfile=read(GS/"eval.json")
    signed=read(BASE/"signatures.json")
    assert signed["test.npz"]==sha(BASE/"test.npz")
    sel=np.array([r["split"]=="test" for r in rows])
    tokens=np.array([r["token"] for r in rows])[sel]
    sample=poses("poses",tokens)
    assert sample.inside.all()
    fields={}
    scores={}
    for k in VIEWS:
        with verified(GS/"trained"/(k+".npz")) as model:
            ix=align(model["token"],tokens)
            fields[k]=sample(model["sdf"][ix])
            scores[k]=-sample(model["logit"][ix])[:,:,5::5].min((2,3))
    with np.load(BASE/"test.npz") as pred:
        ix=align(pred["token"],tokens)
        forecasts={k:pred[k][ix] for k in ("risk","cf_joint")}
    paths=[]
    for t in tokens:
        with np.load(GS.parent/"value70-v3"/"training"/(t+".npz")) as z:
            assert z["token"].item()==t
            paths.append(z["paths"])
    picks,gate=decisions(np.stack(paths),forecasts,np.zeros(len(tokens),int),fields,sample.inside.all((2,3)))
    with verified(GS/"labels_wide.npz") as labels:
        np.testing.assert_array_equal(labels["token"][sel],tokens)
        hard=labels["hard"][sel]
        half=labels["distance"][sel].min((2,3))
        actual=labels["dense_distance"][sel]
        dense=actual.min((2,3))
    fail=hard[:,:,1]<1.-1.e-10
    np.testing.assert_array_equal(fail,dense<0)
    result=dict(windows=len(tokens),candidates=fail.size,failures=int(fail.sum()),
                map_half=bands(fail,half),map_dense=bands(fail,dense),arms={},gate=gate,policy={})
    for k in VIEWS:
        d=fields[k]
        nearest=d.min((2,3))
        diag=diagnostic(fail,scores[k])
        locked=evalfile["arms"][k]["splits"]["test"]
        assert abs(diag["auc"]-locked["auc"])<1.e-6
        report=dict(logit_half=diag,locked=locked,meters_half=bands(fail,d[:,:,5::5].min((2,3))),
                    meters_dense=bands(fail,nearest),sdf_dense=diagnostic(fail,-nearest),
                    per_drive=evalfile["arms"][k]["drives"]["test"])
        if k!="A8":
            e=evidence(fields,k,"adaptive")
            report["adaptive"]=diagnostic(fail,-e.clearance_after_buffer)
            report["adaptive_original"]=ev.alerts(fail[:,0],-e.clearance_after_buffer[:,0],
                                                 np.ones(len(tokens),bool),0.)
            report["adaptive_only"]=dict(tp=int((fail&e.caution).sum()),fp=int((~fail&e.caution).sum()))
        result["arms"][k]=report
        print(k,"matched logit",diag["matched"]["tp"],"dense",
              [(d["tp"],d["fp"]) for d in report["meters_dense"].values()],
              "adaptive",report.get("adaptive",{}).get("zero"))
    for k,a in picks.items():
        idx=np.arange(len(a))
        h=hard[idx,a]
        result["policy"][k]=dict(replaced=int((a!=0).sum()),different=int((a!=picks["cf"]).sum()),
            pass_all=int((h>=1-1.e-10).all(1).sum()),failures=(h<1-1.e-10).sum(0).tolist())
    result["refs"]={f:sha(OUT/f) for f in ("PROTOCOL.md","poses.json","../gsroad-v1/eval.json",
        "../gsroad-v1/labels_wide.json","../failure70-v1/signatures.json")}
    result["source"]=sha(Path(__file__))
    result["decision_source"]=sha(Path(__file__).with_name("roadmargin_issue.py"))
    result["margin_source"]=sha(Path(rm.__file__))
    print("official",result["failures"],"cf",result["policy"]["cf"],
          "changes",sum(x["different"] for x in result["policy"].values()))
    save(OUT/"diagnostics.json",result)


if __name__=="__main__":
    run()
