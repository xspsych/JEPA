"""Issue both rosters from signed inputs only. The evaluator runs in separate processes."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from query70_data import OUT,PRIOR,read,write,sha,checked,refs,env,descriptors,Inputs,VisualBank
from query70_train import restore,policies,forecast,original,SEEDS
from value70_issue import observations


def panels(added):
    source=PRIOR/("panel" if added else "repeat")
    seal=read(PRIOR/"MANIFEST.json")
    for name in ("issued.json","predicted.npz"):
        path=source/name
        assert seal[path.relative_to(PRIOR.parents[2]).as_posix()]==sha(path)
    previous=read(source/"issued.json")
    fixed=checked(source/"predicted.npz")
    roster=previous["rows"]
    if added:
        d=checked(source/"inputs.npz")
        assert sha(source/"inputs.npz")==read(source/"inputs.json")["data"]
        old=checked(source/"prior.npz")["action"]
    else:
        rows,d=observations()
        d["token"]=np.array(list(rows))
        old=fixed["old"]
    assert list(d["token"])==list(roster)==list(fixed["token"])
    assert all(row["paths"]==p.tolist() for row,p in zip(roster.values(),d["paths"],strict=True))
    v5_source=source/"issued.json" if added else PRIOR.parent/"rank70-v5/rescue/issued.json"
    np.testing.assert_array_equal(old,[r["choices"]["combined_repair"]["action"] for r in read(v5_source)["rows"].values()])
    return d,roster,fixed,old,source


def calculate(added,models,stats,visual,lock,device):
    d,rows,fixed,prior,source=panels(added)
    f=descriptors(d,env(added))
    tree=original(f)
    for key,x in zip(("_now","_return"),tree,strict=True):
        np.testing.assert_allclose(x,fixed["blind_1717"+key],atol=1.e-9,rtol=0.)
    block=Inputs(f,stats,visual,d["token"],device)
    prediction=forecast(models,block)
    vals,options=policies(d,prediction,tree)
    actions={}
    dump=dict(token=d["token"],prior=prior)
    assert set(options)==set(lock["thresholds"])
    for name,p in options.items():
        actions[name]=np.where(prior,prior,p.select(lock["thresholds"][name]))
        dump[name+"_margin"]=p.margin
        dump[name+"_base_cut"]=np.where(prior,prior,p.select(lock["thresholds"]["baseline"]))
    actions["extend"]=np.where(actions["baseline"],actions["baseline"],actions["attention"])
    if added:
        actions["combined_repair"]=prior
    np.testing.assert_array_equal(actions["baseline"],[r["choices"]["blind_1717"]["action"] for r in rows.values()])
    for name,(now,joint) in {**prediction,**vals}.items():
        dump[name+"_now"]=now
        dump[name+"_return"]=joint
    for i,row in enumerate(rows.values()):
        row["choices"]={name:dict(action=int(v[i])) for name,v in actions.items()}
    return rows,actions,dump,source


def issue(added,models,stats,visual,lock,device):
    rows,actions,dump,source=calculate(added,models,stats,visual,lock,device)
    out=OUT/"panel" if added else OUT
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/"predicted.npz",**dump)
    dependencies=[OUT/key for key in lock["refs"]]+[OUT/"locked.json",OUT/"query.npz",out/"predicted.npz",
                 Path(__file__),source/"issued.json",source/"predicted.npz"]
    dependencies.extend(PRIOR/"panel"/f for f in ("context.npz","control.npz","inputs.npz","prior.npz")
                        if added)
    if not added:
        dependencies.extend(PRIOR.parent/f for f in ("recover70-v2/observations.npz","recover70-v2/extra.npz",
           "rank70-v5/rescue/issued.json","horizon70-v1/context.npz","value70-v3/history.npz"))
    signed={Path(os.path.relpath(f.resolve(),out)).as_posix():sha(f) for f in dependencies}
    write(out/"issued.json",dict(rows=rows,arms=list(actions),refs=signed,context=lock["context"]))
    for label in (("hard",) if added else ("hard","regular","shard")):
        sel=np.array([r["panel"]==label for r in rows.values()])
        print("panel" if added else "main",label,
              {n:(int((v[sel]!=0).sum()),int((v[sel]!=actions["baseline"][sel]).sum())) for n,v in actions.items()},flush=True)


def setup():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lock=read(OUT/"locked.json")
    assert lock["refs"]==refs() and lock["model"]==sha(OUT/"query.npz")
    assert lock["seeds"]==list(SEEDS) and lock["context"]==read(OUT/"context.json")["data"]
    models,stats=restore(device)
    return models,stats,VisualBank(),lock,device


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        args=setup()
        for added in (False,True):
            issue(added,*args)
        write(OUT/"signatures.json",dict(primary=sha(OUT/"issued.json"),panel=sha(OUT/"panel/issued.json"),
                 source=sha(Path(__file__)),locked=sha(OUT/"locked.json")))
