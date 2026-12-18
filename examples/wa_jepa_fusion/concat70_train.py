"""Only widen the inputs of the existing hierarchical predictor. Separate training per arm."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import pickle
import time
import zlib

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import horizon70_train as ht
from horizon70_data import hr
from encoder70_train import OUT as ENC, LAB, PRIOR, sha, read, write, old, tv, qd, checked, SEEDS
import encoder70_train as enc
from encoder70_ranking import ordering
from qinmeng_worldmodel import concat_context as cc

OUT = LAB/"concat70-v1"
MODES = ("concat48","concat_full","wa48","dino48","wa_full","dino_full")
BASE = ("baseline","dino_tree")


def refs():
    prev = read(ENC/"locked.json")
    assert prev["refs"] == enc.refs() and sha(ENC/"readouts.pkl")==prev["model"]
    names = ["PROTOCOL.md","../encoder70-v1/locked.json","../encoder70-v1/context.json",
             "../encoder70-v1/pooled.npz","../encoder70-v1/readouts.pkl","../horizon70-v1/context.npz",
             "../horizon70-v1/horizon.npz","../horizon70-v1/locked.json","../social70-v2/panel/context.npz",
             "../social70-v2/control.npz","../social70-v2/panel/control.npz","../value70-v3/labels.json",
             "../../../qinmeng_worldmodel/concat_context.py","../../../qinmeng_worldmodel/hierarchical_return.py",
             "../../../qinmeng_worldmodel/trajectory_value.py",
             *["../../../examples/wa_jepa_fusion/"+s+".py" for s in ("concat70_train","horizon70_train",
                "horizon70_data","encoder70_ranking","encoder70_train","query70_data","query70_train",
                "social70_train","value70_train","query70_issue","query70_audit")]]
    return {k:sha(OUT/k) for k in names}


def sources():
    wa = qd.env()
    added = qd.env(True)
    channels = checked(ENC/"pooled.npz")
    assert sha(ENC/"pooled.npz")==read(ENC/"context.json")["pooled"]
    tokens = list(channels["token"])
    assert list(wa[0])+list(added[0])==tokens and len(set(tokens))==2151
    assert channels["x"].shape==(2151,4,2,384)
    dino = dict(zip(tokens,channels["x"],strict=True))
    assert sha(ENC/"readouts.pkl")==read(ENC/"locked.json")["model"]
    with (ENC/"readouts.pkl").open("rb") as fp:
        forest,horizon,_ = pickle.load(fp)
    return (wa,added),dino,(enc.trees_wa(),forest),horizon


def packet(d,src,added=False):
    envs,dino,trees,dino_h = src
    wa = envs[int(added)]
    tokens = d["token"]
    assert len(set(tokens))==len(tokens)
    x = np.stack([wa[0][t] for t in tokens])
    y = np.stack([dino[t] for t in tokens])
    # Zero padding was used only by the archived DINO projection, never as visual channels.
    padded = np.pad(y,((0,0),(0,0),(0,0),(0,128)))
    w24 = hr.compress(x,wa[2])
    d24 = hr.compress(padded,dino_h[1])
    a,b = cc.aligned_channels(x,y)
    prior = qd.descriptors(d,wa)
    # Remove both old 48-D trajectory-specific latent states, leaving physical descriptors only.
    base = tv.descriptors(d["paths"],d["camera"],d["history"]).astype(np.float32)
    np.testing.assert_array_equal(prior[0][:,:,:-96],base)
    return dict(wa=a,dino=b,wa24=w24,dino24=d24,physical=base,tail=prior[1],prior=prior)


def fit_projections(p):
    return {k:cc.fit_projection(p[k]) for k in ("wa","dino")}


def visual(p,proj,mode):
    if mode == "concat48":
        return cc.visual_inputs(p["wa"],p["dino"],p["wa24"],p["dino24"],mode)
    if mode in ("wa48","dino48"):
        branch=mode[:-2]
        return cc.project(p[branch],proj[branch])
    return cc.visual_inputs(p["wa"],p["dino"],None,None,mode)


def statistics(d,z):
    out = {}
    for k,x in hr.raw(d,z).items():
        flat=x.reshape(-1,x.shape[-1])
        out[k+"_m"]=flat.mean(0,dtype=float).astype(np.float32)
        out[k+"_s"]=flat.std(0,dtype=float).clip(.001).astype(np.float32)
    return out


@torch.inference_mode()
def design(p,x,nets):
    n = len(x["shared"])
    states=[]
    for net in nets:
        initial=net.start(x["shared"],x["memory"])[:,None].expand(n,25,48)
        endpoint=net.rollout(initial.reshape(n*25,48),x["commands"].reshape(n*25,8,3))[0]
        states.append(endpoint.reshape(n,25,48).numpy())
    assert len(states)==2
    now=np.concatenate([p["physical"],*states],2)
    assert np.isfinite(now).all() and now.shape==p["prior"][0].shape
    return enc.views((now,p["tail"]))


def train_one(mode,smoke=False):
    d,p,proj,truth,tails = WORK
    tic=time.monotonic()
    z=visual(p,proj,mode)
    stats=statistics(d,z)
    x=hr.prepare(d,z,stats)
    # Preserve the original supervision for the WA predictor when appending DINO input.
    target="dino24" if mode.startswith("dino") else "wa24"
    y=torch.from_numpy(p[target][:,1])
    with patch.object(ht,"EPOCHS",1 if smoke else ht.EPOCHS):
        nets=[ht.learner(d,x,y,truth,stats,"memory",s) for s in ht.SEEDS]
    features=design(p,x,nets)
    if smoke:
        print("probe",mode,ht.get_widths(x),features[0].shape,flush=True)
        return
    print("trained predictor",mode,round(time.monotonic()-tic,1),flush=True)
    models=[]
    for seed in SEEDS:
        with patch.object(old,"SEED",seed):
            models.append(old.fit(d,features,tails))
    model=(nets,stats,models)
    path=OUT/(mode+".bin")
    path.write_bytes(zlib.compress(pickle.dumps(model,protocol=5),level=1))
    again=restore(mode)
    for a,b in zip(nets,again[0],strict=True):
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    check=design(p,hr.prepare(d,z,again[1]),again[0])
    np.testing.assert_array_equal(check[0],features[0])
    for orig,copy in zip(models,again[2],strict=True):
        for a,b in zip(old.predict(orig,features),old.predict(copy,check),strict=True):
            np.testing.assert_array_equal(a,b)
    meta=dict(source=sha(Path(__file__)),model=sha(path),widths=ht.get_widths(x),vision=z.shape[-1],
              target=target,params=sum(v.numel() for v in nets[0].parameters()),seconds=time.monotonic()-tic)
    print("verified",mode,round(meta["seconds"],1),flush=True)
    return meta


def restore(mode):
    return pickle.loads(zlib.decompress((OUT/(mode+".bin")).read_bytes()))


def key(mode,tag):
    if tag==SEEDS[0]:
        return mode
    return {"baseline":"wa_tree"}.get(mode,mode)+"_"+str(tag)


def predictions(d,src,proj,models,added=False):
    p=packet(d,src,added)
    forecasts={}
    for mode in (*BASE,*MODES):
        if mode in BASE:
            idx=BASE.index(mode)
            seed_models=src[2][idx]
            if idx==0:
                view=enc.views(p["prior"])
            else:
                h,stats=src[3]
                view=design(p,hr.prepare(d,p["dino24"],stats),h)
        else:
            nets,stats,seed_models=models[mode]
            view=design(p,hr.prepare(d,visual(p,proj,mode),stats),nets)
        run=[old.predict(m,view) for m in seed_models]
        for seed,v in zip(SEEDS,run,strict=True):
            forecasts[key(mode,seed)]=v
        forecasts[key(mode,"mean")]=enc.average(run)
    proposals={k:old.propose(d["paths"],*v,"replan",None) for k,v in forecasts.items()}
    return forecasts,proposals


def fit_worker():
    global WORK, LIMIT
    LIMIT=threadpool_limits(limits=1,user_api="blas")
    torch.set_num_threads(2)
    d=old.load_train()["fit"]
    src=sources()
    p=packet(d,src)
    WORK=d,p,fit_projections(p),ht.training_targets(d),old.targets(d)


def load_models(meta):
    assert all(sha(OUT/(k+".bin"))==v["model"] for k,v in meta.items())
    return {k:restore(k) for k in MODES}


def load_projection():
    arrays=checked(OUT/"projection.npz")
    return {k:{col:arrays[k+"_"+col] for col in ("center","basis","scale")} for k in ("wa","dino")}


def main(smoke,reuse):
    torch.set_num_threads(3)
    signature=refs()
    if smoke:
        fit_worker()
        for k in ("concat48","concat_full"):
            train_one(k,True)
        return
    if (OUT/"locked.json").exists():
        raise FileExistsError("Preserve the sealed model")
    if not reuse:
        with ProcessPoolExecutor(max_workers=2,initializer=fit_worker) as pool:
            meta=dict(zip(MODES,pool.map(train_one,MODES),strict=True))
        write(OUT/"trained.json",dict(refs=signature,meta=meta))
    trained=read(OUT/"trained.json")
    assert trained["refs"]==signature
    meta=trained["meta"]
    models=load_models(meta)
    data=old.load_train()
    fit,cal,test=[data[k] for k in ("fit","cal","test")]
    assert [len(x["token"]) for x in (fit,cal,test)]==[791,175,183]
    src=sources()
    proj=fit_projections(packet(fit,src))
    np.savez(OUT/"projection.npz",**{k+"_"+c:v for k,z in proj.items() for c,v in z.items()})
    proj=load_projection()
    _,options=predictions(cal,src,proj,models)
    cuts={k:tv.calibrate(p,cal["hard"],cal["q"][:,:,0]) for k,p in options.items()}
    calibration=old.status(cal,options,cuts)
    assert not any(v["lost"] for v in calibration.values())
    prior=read(ENC/"locked.json")["thresholds"]
    for mode in BASE:
        for seed in (*SEEDS,"mean"):
            name=key(mode,seed)
            assert abs(cuts[name]-prior[name])<1.e-9,(name,cuts[name],prior[name])
    assert refs()==signature
    lock=dict(refs=signature,models=meta,thresholds=cuts,calibration=calibration,trained=sha(OUT/"trained.json"),
              projection=sha(OUT/"projection.npz"),seeds=SEEDS,predictor_seeds=ht.SEEDS,epochs=ht.EPOCHS)
    write(OUT/"locked.json",lock)
    print("cuts",{k:round(cuts[k],5) for k in (*BASE,*MODES)},flush=True)
    pred,opts=predictions(test,src,proj,models)
    metrics=enc.diagnostics(test,pred,opts,cuts)
    valid=test["present"]
    actual=old.targets(test)[valid]*test["q"][valid,:,0,None]
    for k,(now,q) in pred.items():
        metrics[k]["order"]=ordering(q[valid].max(-1),actual.max(-1))
        metrics[k]["instant"]=ordering(now[:,:,0],test["q"][:,:,0])
    write(OUT/"holdout.json",dict(arms=metrics,locked=sha(OUT/"locked.json")))
    print("joint MAE",{k:round(metrics[k]["mae"],5) for k in (*BASE,*MODES)},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--reuse",action="store_true")
    args=cli.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        main(args.smoke,args.reuse)
