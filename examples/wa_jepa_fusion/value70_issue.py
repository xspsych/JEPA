"""Issue policies on current observations only. Does not import the evaluation engine."""
from pathlib import Path
import json,pickle
import numpy as np
from value70_train import DEST,V2,LAB,read,sha,decisions,tv
from recover70_issue import gate as legacy_gate, propose as legacy_propose, predict as legacy_predict


def observations():
    root=LAB.parents[1]
    historical=read(V2/"MANIFEST.json")
    files=["extra-issued.json","observations.npz","extra.npz","trees.pkl","calibration.json"]
    for name in files:
        path=V2/name
        assert sha(path)==historical[path.relative_to(root).as_posix()]
    rows=read(V2/"extra-issued.json")["rows"]
    tokens=list(rows)
    cameras=[]
    seq=[]
    for name in ("observations","extra"):
        with np.load(V2/(name+".npz")) as d:
            seq.extend(d["token"].tolist())
            cameras.append(d["x"])
            assert all(rows[t]["paths"]==p.tolist() for t,p in zip(d["token"],d["paths"],strict=True))
    assert tokens==seq and len(seq)==708
    history=read(DEST/"history.json")
    assert history["data"]==sha(DEST/"history.npz") and history["issued"]==sha(V2/"extra-issued.json")
    assert history["source"]==sha(Path(__file__).with_name("value70_history.py"))
    with np.load(DEST/"history.npz") as d:
        assert tokens==list(d["token"])
        h=d["x"]
    assert set(tokens).isdisjoint(s["token"] for s in read(DEST/"roster.json")["samples"])
    paths=np.array([r["paths"] for r in rows.values()])
    return rows,dict(paths=paths,camera=np.concatenate(cameras),history=h)


def old_policy(block):
    with (V2/"trees.pkl").open("rb") as stream:
        models=pickle.load(stream)
    cutoff=read(V2/"calibration.json")["arms"]["full_replan"]["threshold"]
    estimates=legacy_predict(models,block["camera"])
    k,g=legacy_propose(estimates,block["paths"],2,actions=list(range(25)))
    return legacy_gate(k,g,cutoff)


def run():
    meta=read(DEST/"calibration.json")
    assert meta["model"]==sha(DEST/"models.pkl") and meta["module"]==sha(Path(tv.__file__))
    assert meta["training"]==sha(Path(__file__).with_name("value70_train.py"))
    assert meta["features"]==sha(Path(__file__).with_name("value70_history.py"))
    assert meta["recipe"]==sha(DEST/"DESIGN.md")
    models=pickle.loads((DEST/"models.pkl").read_bytes())
    rows,block=observations()
    legacy=old_policy(block)
    assert np.array_equal(legacy,[r["choices"]["full_replan"]["action"] for r in rows.values()])
    chosen=dict(v2=legacy)
    details={"token":np.asarray(list(rows))}
    for arm,p,est in decisions(models,block):
        if arm=="replan":
            details["gain"]=est.gain
            details["harm"]=est.harm
            details["eligible"]=p.eligible
            details["utility"]=p.utility
            chosen["direct"]=p.select(.02)
        details["margin_"+arm]=p.margin
        chosen[arm]=p.select(meta["thresholds"][arm])
    chosen["cascade"]=np.where(legacy!=0,legacy,chosen["mixed"])
    for i,(t,r) in enumerate(rows.items()):
        r["choices"]={k:dict(action=int(a[i])) for k,a in chosen.items()}
    np.savez_compressed(DEST/"predicted.npz",**details)
    refs=["models.pkl","history.npz","history.json","calibration.json","predicted.npz",
          "DESIGN.md","../recover70-v2/MANIFEST.json","../recover70-v2/trees.pkl",
          "../../../qinmeng_worldmodel/trajectory_value.py",
          *["../../../examples/wa_jepa_fusion/"+n+".py" for n in ("value70_train","value70_issue","value70_history","recover70_issue")]]
    report=dict(rows=rows,arms=list(chosen),refs={f:sha(DEST/f) for f in refs})
    (DEST/"issued.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    for name in ("hard","regular","shard"):
        print(name,{a:sum(r["choices"][a]["action"]!=0 for r in rows.values() if r["panel"]==name) for a in chosen})


if __name__=="__main__":
    run()
