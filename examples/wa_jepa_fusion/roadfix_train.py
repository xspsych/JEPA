"""Fit on NAVTrain only. Lock the nine comparisons before generating any Hard choices."""
from pathlib import Path
import os
import time
import joblib
from threadpoolctl import threadpool_limits

from roadmargin_issue import GS, BASE, read, save, sha, align, verified, np, fw, VIEWS
from qinmeng_worldmodel import road_transition as rt, trajectory_value as tv

LAB=GS.parent
OUT=LAB/"roadfix-v1"
ADV=LAB/"advantage70-v1"
V3=LAB/"value70-v3"
OLD_CUT=read(BASE/"locked.json")["cuts"]["cf"]
ARMS=[v+"_"+mode for mode in rt.MODES for v in VIEWS]


def refs(files):
    return {Path(os.path.relpath(f.resolve(),OUT)).as_posix():sha(f) for f in files}


def check(files):
    for name,h in files.items():
        assert sha(OUT/name)==h,name


def metrics_now(m):
    weights=np.array([5.,5.,2.,2.])
    return m[...,:4].prod(axis=-1)*(m[...,4:]@weights)/weights.sum()


def cohort(part):
    assert part in ("fit","cal","test")
    records=[r for r in read(GS/"roster.json")["rows"] if r["split"]==part]
    ids=[r["token"] for r in records]
    files=read(V3/"labels.json")["files"]
    paths,metrics=[],[]
    for t in ids:
        p=V3/"training"/(t+".npz")
        assert sha(p)==files[t]
        with np.load(p) as z:
            assert z["token"].item()==t
            paths.append(z["paths"])
            metrics.append(z["metrics"])
    m=np.stack(metrics)
    return dict(token=np.array(ids),paths=np.stack(paths),hard=m[:,:,:4],q=metrics_now(m),
                drive=np.asarray([r["drive"] for r in records]))


def previous(name,tokens):
    assert name in ("cal.npz","test.npz","predicted.npz","panel/predicted.npz")
    for folder in (BASE,ADV):
        f=folder/name
        if f.name=="predicted.npz":
            assert sha(f)==read(f.with_name("issued.json"))["refs"][f.name]
        elif folder==BASE:
            assert sha(f)==read(BASE/"signatures.json")[name]
        else:
            assert sha(f)==read(folder/"MANIFEST.json")[f.relative_to(LAB.parents[1]).as_posix()]
    with np.load(BASE/name) as p,np.load(ADV/name) as a:
        ix=align(p["token"],tokens)
        np.testing.assert_array_equal(p["token"],a["token"])
        now=p["cf_now"][ix]
        future=p["cf_future_metrics"][ix,:,:,0].astype(float)
        joint=p["cf_joint"][ix]
        np.testing.assert_array_equal(fw.backup(now,future,"cf"),joint)
        wa,student=a["wa_risk"][ix],a["joint_risk"][ix]
        risk=p["risk"][ix]
        np.testing.assert_array_equal(np.maximum(wa,student),risk)
    return dict(wa=wa,student=student,risk=risk,now=now,future=future,joint=joint)


def evaluate(d,proposal,cut):
    action=proposal.select(cut)
    idx=np.arange(len(action)),action
    h=d["hard"]
    delta=h[idx]-h[:,0]
    bad=(delta< -1.e-10).any(1)
    loss=d["q"][idx]-d["q"][:,0]
    return dict(changed=int((action>0).sum()),lost=int(bad.sum()),
                lost_score=int((loss<-.05).sum()),repaired=int(((delta>1.e-10).any(1)&~bad).sum()),
                mean_delta=float(100*loss.mean()),eligible=int(proposal.eligible[:,1:].any(1).sum()),
                with_old_cut=int((proposal.select(OLD_CUT)>0).sum()))


def train():
    if (OUT/"locked.json").exists():
        raise FileExistsError("The models have already been sealed")
    check(read(OUT/"inputs.json")["refs"])
    fit,cal=cohort("fit"),cohort("cal")
    assert not set(fit["drive"]).intersection(cal["drive"])
    assert len(fit["drive"])==791 and len(cal["drive"])==175
    original=previous("cal.npz",cal["token"])
    ref=fw.propose(cal["paths"],original["joint"],original["risk"])
    assert tv.calibrate(ref,cal["hard"],cal["q"])==OLD_CUT
    files=[Path(__file__),Path(rt.__file__),Path(fw.__file__),Path(tv.__file__),
           OUT/"PROTOCOL.md",OUT/"inputs.json",OUT/"inputs.npz",GS/"roster.json",
           V3/"labels.json",BASE/"locked.json",BASE/"cal.npz",ADV/"cal.npz"]
    lock=dict(seeds=rt.SEEDS,calibration={},cuts={},curves={},models={},reference=evaluate(cal,ref,OLD_CUT))
    with verified(OUT/"inputs.npz") as p:
        train_ix=align(p["token"],fit["token"])
        cal_ix=align(p["token"],cal["token"])
        assert p["valid"][np.r_[train_ix,cal_ix]].all()
        for view in VIEWS:
            start=time.perf_counter()
            d=p[view]
            x=rt.describe(d[train_ix],fit["paths"])
            forest=rt.fit(x,fit["hard"][:,:,1],fit["q"],fit["drive"])
            model=OUT/(view+".joblib")
            joblib.dump(forest,model,compress=1)
            files.append(model)
            lock["models"][view]=dict(file=model.name,sha=sha(model))
            raw,_,val=rt.infer(forest,rt.describe(d[cal_ix],cal["paths"]))
            curve=rt.calibrator(raw,cal["hard"][:,:,1])
            lock["curves"][view]=curve
            prob=rt.calibrate_probability(raw,curve)
            for mode in rt.MODES:
                arm=view+"_"+mode
                prop=rt.revised(mode,cal["paths"],original,prob,val)
                cut=tv.calibrate(prop,cal["hard"],cal["q"])
                report=evaluate(cal,prop,cut)
                assert report["lost"]==report["lost_score"]==0
                lock["cuts"][arm]=cut
                lock["calibration"][arm]=report
                print(arm,round(cut,5),report,flush=True)
            print(view,round(time.perf_counter()-start,2),flush=True)
    lock["refs"]=refs(files)
    save(OUT/"locked.json",lock)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        train()
