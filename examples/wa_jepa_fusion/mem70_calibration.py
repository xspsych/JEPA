"""Local calibration sensitivity with frozen predictors. No planning thresholds are changed."""
from pathlib import Path
import numpy as np
from mem70_train import (OUT as V1,BASE,read,sha,save,mw,cohort,previous,plan,tv,rt,digest)


def audit(root,arm,d,base):
    lock=read(root/"locked.json")
    f=root/"cal.npz"
    assert sha(f)==lock["refs"]["cal.npz"]
    with np.load(f) as z:
        np.testing.assert_array_equal(z["token"],d["token"])
        pred=z[arm].astype(float).mean(0)
    tr=d["drive"]
    raw=pred[:,:,mw.WIDTH+1]
    hard=d["hard"]
    rows=np.arange(len(tr))
    def threshold(use):
        curve=rt.calibrator(raw[use],hard[use,:,1])
        p=plan(d["paths"],base,pred,curve)
        j=rows,p.action
        harm=(hard[j]<hard[:,0]-1.e-10).any(1)
        q=d["q"][j]-d["q"][:,0]
        bad=(harm|(q<-.05))&use
        cut=max(.02,float(p.margin[bad].max(initial=0.)))
        i=int(np.argmax(np.where(bad,p.margin,-np.inf)))
        valid=(cut>.02)
        return dict(cut=cut,windows=int(use.sum()),harmful_top=int(bad.sum()),hard_losses=int((harm&use).sum()),
                    cause=(dict(token=str(d["token"][i]),action=int(p.action[i]),hard=bool(harm[i]),
                                current_delta=float(q[i]),drive=str(tr[i])) if valid else None))
    all_rows=threshold(np.ones(len(tr),bool))
    assert abs(all_rows["cut"]-lock["cuts"][arm])<1.e-10
    differences={str(g):threshold(tr!=g) for g in np.unique(tr)}
    return dict(full=all_rows,exclude_one_calibration_drive=differences)


def main():
    d=cohort("cal")
    base=previous("cal.npz",d["token"])
    v2=V1.parent/"mem70-v2"
    report,files={},[Path(__file__),BASE/"cal.npz"]
    for key,root in (("v1",V1),("v2",v2)):
        files.extend([root/"locked.json",root/"cal.npz"])
        report[key]={arm:audit(root,arm,d,base) for arm in ("B8_memory","C8_memory")}
    refs=digest(files)
    save(v2/"calibration_check.json",dict(rows=report,scope="Frozen models; refit only the isotonic curve "
             "and cutoff after dropping a calibration drive, no scoring or policy replacement.",
             relative_to="mem70-v1",refs=refs))
    for v,arms in report.items():
        for a,info in arms.items():
            print(v,a,info["full"]["cut"],info["full"]["cause"],
                  [round(k["cut"],5) for k in info["exclude_one_calibration_drive"].values()])


if __name__=="__main__":
    main()
