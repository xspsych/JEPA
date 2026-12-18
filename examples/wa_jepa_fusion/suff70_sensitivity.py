"""Exploratory robustness, no change to frozen tests. Check drive weights and a nonlinear tree readout."""
from pathlib import Path
import time
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from suff70_data import OUT,get_rows,features,labels,design,TASKS,SIZES,BLOCKS,load,sha
from suff70_eval import PAIRS,scores,summary


def report(loss,drive):
    avg,d=summary(loss,drive)
    return dict(equal_drive=avg.tolist(),equal_window=loss.mean(0).tolist(),
                per_drive={k:v.tolist() for k,v in d.items()})


def run():
    start=time.perf_counter()
    token,part,drive=get_rows()
    fit,cal,test=[part==k for k in ("fit","cal","test")]
    y,keep=labels(token)
    blocks,perm=features(token,part,drive)
    z=np.concatenate([np.eye(k)[y[:,:,j]] for j,k in enumerate(SIZES)],axis=2)
    common=keep.all(2)
    train=(fit[:,None]&common).ravel()
    hold=~fit
    assert common[hold].all()
    yt=z.reshape(-1,sum(SIZES))[train]
    prior=yt.mean(0)
    uniform=np.concatenate([np.ones(k)/k for k in SIZES])
    reportdata=dict(source=sha(Path(__file__)),reference=sha(OUT/"summary.json"),tasks=TASKS,
                 train_windows=int(common[fit].all(1).sum()),train_pairs=int(train.sum()),
                 note="After primary evaluation. Fixed tree settings. Only rows with every label valid. "
                      "First column nats, second multiclass Brier. Positive paired differences favor additions.")
    with load(OUT/"predictions.npz") as probe:
        main={k:scores(probe[k].astype(float).mean(0),y[test],keep[test]) for k in BLOCKS}
        reportdata["primary"]={k:report(v,drive[test]) for k,v in main.items()}
    forecasts={}
    def normalize(key,p):
        for prob in np.split(p,np.cumsum(SIZES)[:-1],axis=-1):
            np.testing.assert_allclose(prob.sum(-1),1.,atol=1.e-6)
        forecasts[key]=p
    for k,p in (("prior",prior),("uniform",uniform)):
        normalize(k,np.broadcast_to(p,(*y[hold].shape[:2],len(p))))
    for k in BLOCKS:
        x=design(blocks,perm,k)
        # Remove only constant columns, keep the number of attempted splits fixed at 32.
        active=x[train].std(0)>1.e-6
        x=x[:,active]
        tree=ExtraTreesRegressor(n_estimators=96,max_depth=12,min_samples_leaf=50,max_features=32,
                                 n_jobs=4,random_state=481)
        tree.fit(x[train],yt)
        p=tree.predict(x[np.repeat(hold,25)]).reshape(int(hold.sum()),25,-1)
        # Fixed 1 percent shrinkage prevents zero log scores for rare events.
        normalize(k,.99*p+.01*prior)
        print(k,round(time.perf_counter()-start,2),flush=True)
    for name,s in (("test",test),("cal",cal),("six",hold)):
        losses={k:scores(p[s[hold]],y[s],keep[s]) for k,p in forecasts.items()}
        reportdata[name]={k:report(v,drive[s]) for k,v in losses.items()}
        for old,new in PAIRS:
            reportdata[name][new+"_vs_"+old]=report(losses[old]-losses[new],drive[s])
    dst=OUT/"sensitivity.npz"
    with dst.open("xb") as f:
        np.savez_compressed(f,token=token[hold],split=part[hold],**forecasts)
    reportdata["data"]=sha(dst)
    with (OUT/"sensitivity.json").open("x",encoding="utf-8") as f:
        json.dump(reportdata,f,indent=2,allow_nan=False)
    for k,i in [("current_vs_state",0),("history_vs_state",0),("history_vs_current",0),
                ("B8_vs_state",2),("C8_vs_state",2),("endpoint_B8_vs_endpoint",2)]:
        s=reportdata["six"][k]
        print(k,s["equal_drive"][i],sum(v[i][0]>0 for v in s["per_drive"].values()))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
