"""Make all action decisions on both panels before any native score query."""
from pathlib import Path
import os
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from advantage70_train import (OUT,PREV,ARMS,CASES,prior,read,write,sha,checked,refs,rr,load_models,
                               sources,history_grid,inputs,frozen_cnn,infer,write_predictions)
from query70_issue import panels
from separate70_replay import add_if_safe

ARCHIVE=PREV/"retained"
CONTROLS=("baseline","history","fpd_1718")
FIXED={"distill_fixed":("distill","control"),"joint_fixed":("joint","relative")}


def decide(paths,forecasts,cuts,anchors,wa,initial):
    actions=dict(anchors)
    gate={}
    for k in (*CASES,*FIXED):
        model,threshold=FIXED.get(k,(k,k))
        now,joint,risk=forecasts[model]
        p=rr.propose(paths,now,joint,risk)
        raw=np.where(initial,initial,p.select(cuts[threshold]))
        actions[k]=add_if_safe(anchors["history"],raw,wa,risk)
        for name,anchor in (("history",anchors["history"]),("fpd_1718",anchors["fpd_1718"])):
            if name=="fpd_1718" and k not in ARMS:
                continue
            mode=k if name=="history" else k+"_plus"
            if name!="history":
                actions[mode]=add_if_safe(anchor,raw,wa,risk)
            free=anchor==0
            offered=free&(raw!=0)
            veto=offered&(actions[mode]==0)
            gate[mode]=dict(free=int(free.sum()),feasible=int((free&p.eligible[:,1:].any(1)).sum()),
                  positive=int((free&(p.margin>0)).sum()),proposed=int(offered.sum()),
                  veto=int(veto.sum()),added=int((anchor!=actions[mode]).sum()))
            assert gate[mode]["proposed"]==gate[mode]["veto"]+gate[mode]["added"]
        if k in ARMS:
            actions[k+"_raw"]=raw
    return actions,gate


def issue(added,src,cnn,grid,stats,models,lock):
    tag="panel" if added else ""
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    archive=ARCHIVE/tag
    d,rows,_,initial,source=panels(added)
    old=read(archive/"issued.json")
    assert list(rows)==list(old["rows"])
    assert all(sha(archive/k)==v for k,v in old["refs"].items())
    anchors={k:np.array([r["choices"][k]["action"] for r in old["rows"].values()]) for k in CONTROLS}
    for a,b in zip(CONTROLS[:-1],CONTROLS[1:],strict=True):
        keep=anchors[a]!=0
        np.testing.assert_array_equal(anchors[a][keep],anchors[b][keep])
    x,_,wa=inputs(d,src,cnn,grid,stats,added)
    frozen=prior.PREV/tag/"predicted.npz"
    with np.load(frozen,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"],d["token"])
        np.testing.assert_array_equal(z["prior"],initial)
        np.testing.assert_allclose(z["baseline_now"][:,:,1:5],wa,atol=1.e-10,rtol=0)
    values=infer(models,x)
    assert list(values)==lock["arms"]
    actions,gate=decide(d["paths"],values,lock["thresholds"],anchors,wa,initial)
    if added:
        actions["combined_repair"]=initial
    for action in actions.values():
        np.testing.assert_array_equal(action[initial!=0],initial[initial!=0])
    for j,row in enumerate(rows.values()):
        row["choices"]={k:dict(action=int(v[j])) for k,v in actions.items()}
    write_predictions(folder/"predicted.npz",d,values,wa,initial)
    files=[OUT/f for f in (*lock["refs"],*lock["inputs"])]
    files.extend([OUT/spec["path"] for spec in lock["models"].values()])
    files.extend([OUT/"locked.json",Path(__file__),folder/"predicted.npz",archive/"issued.json",
                  source/"issued.json",source/"predicted.npz",frozen])
    signed={Path(os.path.relpath(f.resolve(),folder)).as_posix():sha(f) for f in files}
    write(folder/"issued.json",dict(rows=rows,refs=signed,gate=gate,arms=list(actions)))
    print(tag or "main",len(rows),len(actions),{m:gate[m] for m in ARMS},flush=True)


def main():
    torch.set_num_threads(3)
    lock=read(OUT/"locked.json")
    assert lock["refs"]==refs() and all(sha(OUT/k)==v for k,v in lock["inputs"].items())
    if any((p/"results.json").exists() for p in (OUT,OUT/"panel")):
        raise FileExistsError("Keep the original signed decisions")
    src,cnn,grid=sources(),frozen_cnn(),history_grid()
    models=load_models(lock["models"])
    stats=checked(OUT/"norm.npz")
    for added in (False,True):
        issue(added,src,cnn,grid,stats,models,lock)
    write(OUT/"signatures.json",{name:sha(OUT/name) for name in (
          "issued.json","panel/issued.json","locked.json","test.json","test.npz","fitting.json")})


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
