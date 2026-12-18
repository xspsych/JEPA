"""Cache the features for current and subsequent actions, without evaluation labels."""
from pathlib import Path
import time
import numpy as np
from value70_train import LAB,read,write,sha
from qinmeng_worldmodel import social_rollout as sr, social_clearance as sc

OUT=LAB/"social70-v2"


def load(tag):
    meta=read(OUT/(tag+".json"))
    path=OUT/(tag+".npz")
    assert meta["data"]==sha(path)
    with np.load(path,allow_pickle=False) as z:
        result=dict(z)
    assert len(result["token"])==len(set(result["token"]))==1857
    return result


def main():
    start=time.monotonic()
    models=read(OUT/"actors.json")
    assert sha(Path(sr.__file__))==models["module"]
    assert sha(OUT/"tail.npz")==read(OUT/"tail.json")["data"]
    actors=load("actors")
    ctrl=load("control")
    tokens=ctrl["token"]
    assert set(tokens)==set(actors["token"])
    d=sc.dense(actors,tokens)
    states=dict(token=tokens)
    stats={}
    for mode in sc.MODES[1:]:
        blocks=[]
        for j in range(0,len(tokens),48):
            sl=slice(j,j+48)
            blocks.append(sc.rollout({k:v[sl] for k,v in d.items()},mode,ctrl["first"][sl],ctrl["second"][sl]))
        a,b,lag=[np.concatenate(h) for h in zip(*blocks,strict=True)]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        stats[mode]=dict(shifted=int((lag>.1).sum()),branches=int(lag.size),
            changed_world=int((np.ptp(lag,axis=(1,2))>.1).sum()),max_lag=float(lag.max()))
        states[mode+"_first"]=a
        states[mode+"_tail"]=b
        if mode=="reactive":
            states["lag"]=lag
        print(mode,stats[mode],time.monotonic()-start,flush=True)
    np.savez_compressed(OUT/"clearance.npz",**states)
    info=dict(source=sha(Path(__file__)),module=sha(Path(sc.__file__)),rollout=sha(Path(sr.__file__)),
          control=sha(OUT/"control.json"),motion=sha(OUT/"actors.json"),
          stats=stats,data=sha(OUT/"clearance.npz"))
    write(OUT/"clearance.json",info)


if __name__=="__main__":
    main()
