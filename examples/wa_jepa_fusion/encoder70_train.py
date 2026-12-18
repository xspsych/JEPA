"""Train matched DINO and crossed vision branches. All thresholds use calibration drives only."""
import argparse
from pathlib import Path
import pickle
import time
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score, average_precision_score
import horizon70_train as ht
import query70_data as qd
import query70_train as qt
from query70_train import SEEDS, PRIOR, sha, read, write, old, tv, checked
from peer_rank_paths import LAB

OUT = LAB/"encoder70-v1"
B = qd.OUT
ORDER = {"wa_attention":("wa","wa"), "attention":("dino","dino"),
         "wa_dino":("wa","dino"), "dino_wa":("dino","wa")}
BASE_SEEDS = ("baseline","wa_tree_1718","wa_tree_1719")
ALT_SEEDS = ("dino_tree","dino_tree_1718","dino_tree_1719")


def refs():
    b = read(B/"locked.json")
    assert qd.refs() == b["refs"] and b["model"] == sha(B/"query.npz")
    assert b["context"] == read(B/"context.json")["data"]
    assert sha(PRIOR/"repeat/extra.pkl")==read(PRIOR/"repeat/locked.json")["model"]
    d = read(OUT/"context.json")
    assert d["meta"] == sha(OUT/"context.npz") and d["pooled"] == sha(OUT/"pooled.npz")
    assert d["code"] == sha(Path(__file__).with_name("encoder70_context.py"))
    assert d["source"] == read(B/"context.json")["source"]
    names = ["PROTOCOL.md","context.npz","context.json","pooled.npz","../query70-b/locked.json",
             "../query70-b/query.npz","../social70-v2/repeat/extra.pkl","../social70-v2/repeat/locked.json",
             "../../../qinmeng_worldmodel/hierarchical_return.py",
             *["../../../examples/wa_jepa_fusion/"+s+".py" for s in
               ("encoder70_train","encoder70_context","query70_data","query70_train","query70_issue",
                "query70_audit","horizon70_data","horizon70_train","social70_train")]]
    return {k:sha(OUT/k) for k in names}


class DinoBank(qd.VisualBank):
    def __init__(self, wa):
        meta = read(OUT/"context.json")
        assert qd.digest(meta["path"]) == meta["data"]
        a = checked(OUT/"context.npz")
        original = checked(B/"context.npz")
        for k in ("token","fit_index"):
            np.testing.assert_array_equal(a[k],original[k])
        assert len(a["token"]) == 2151 and list(wa.lookup)==list(a["token"])
        self.lookup,self.uv,self.mask = wa.lookup,wa.uv,wa.mask
        self.data = np.load(meta["path"],mmap_mode="r",allow_pickle=False)
        assert self.data.shape==wa.data.shape and self.data.dtype==np.int8
        self.ratio = torch.tensor(a["scale"]/a["std"],dtype=torch.float32)
        assert torch.isfinite(self.ratio).all() and (self.ratio>0).all()


def resources():
    wa = qd.VisualBank()
    banks = dict(wa=wa,dino=DinoBank(wa))
    pooled = checked(OUT/"pooled.npz")
    assert list(pooled["token"]) == list(wa.lookup)
    x = pooled["x"]
    assert x.shape==(2151,4,2,384) and np.isfinite(x).all()
    # Compatibility with the fixed 512-wide pooled format. No other encoder in the padding.
    x = np.pad(x,((0,0),(0,0),(0,0),(0,128)))
    return banks,dict(zip(pooled["token"],x,strict=True))


def fit_horizon(fit,pool,start):
    stats = ht.train_stats(fit,pool)
    x,z = ht.inputs(fit,pool,stats)
    truth = ht.training_targets(fit)
    models = []
    for seed in ht.SEEDS:
        models.append(ht.learner(fit,x,z,truth,stats,"memory",seed))
        print("memory",seed,round(time.monotonic()-start,1),flush=True)
    return models,stats


def features(d,wa,pool,horizon):
    # Only the control trajectories and their index are shared with WA.
    h,stats = horizon
    di = (pool,h,stats,*wa[3:])
    a,b = qd.descriptors(d,wa),qd.descriptors(d,di)
    np.testing.assert_array_equal(a[1],b[1])
    np.testing.assert_array_equal(a[0][:,:,:-96],b[0][:,:,:-96])
    assert not np.array_equal(a[0][:,:,-96:],b[0][:,:,-96:])
    return dict(wa=a,dino=b)


def trees_wa():
    first = pickle.loads((PRIOR/"models.pkl").read_bytes())["blind"]
    extra = pickle.loads((PRIOR/"repeat/extra.pkl").read_bytes())
    return [first,extra["blind_1718"],extra["blind_1719"]]


def views(feat):
    a,b = feat
    return a,np.concatenate([a,b],axis=2),None


def train(fit,wa,pool,banks,device):
    start = time.monotonic()
    h = fit_horizon(fit,pool,start)
    feats = features(fit,wa,pool,h)
    y = old.targets(fit)
    forests = []
    for seed in SEEDS:
        with patch.object(old,"SEED",seed):
            forests.append(old.fit(fit,views(feats["dino"]),y))
        print("tree",seed,round(time.monotonic()-start,1),flush=True)
    labels = qt.targets(fit,device)
    heads,loss = {},{}
    for name,(state,visual) in ORDER.items():
        if name=="wa_attention":
            continue
        f = feats[state]
        norm = qd.normalization(*f)
        x = qd.Inputs(f,norm,banks[visual],fit["token"],device)
        group = {}
        for seed in SEEDS:
            key = name+"_"+str(seed)
            model,loss[key] = qt.learner(x,labels,"attention",seed)
            group[key] = model.cpu()
            print(key,round(loss[key][-1],5),round(time.monotonic()-start,1),flush=True)
        heads[name] = (group,norm)
        del x
    bundle = (forests,h,heads)
    with (OUT/"readouts.pkl").open("wb") as fp:
        pickle.dump(bundle,fp,protocol=5)
    return bundle,loss


def prepare(bundle,device):
    forests,h,heads = bundle
    for group,_ in heads.values():
        for m in group.values():
            m.to(device)
    bmodels,norm = qt.restore(device)
    heads = {**heads,"wa_attention":({"wa_"+k:v for k,v in bmodels.items() if k.startswith("attention_")},norm)}
    return (trees_wa(),forests),h,heads


def load(device):
    with (OUT/"readouts.pkl").open("rb") as fp:
        return prepare(pickle.load(fp),device)


def average(preds):
    return tuple(np.mean(item,0) for item in zip(*preds,strict=True))


def stable_bias(uv,visible):
    # CUDA scatter_add can round at a different half precision boundary.
    # Use the same fixed CPU accumulation as the B cross-check for all evaluations.
    return footprint(uv.cpu(),visible.cpu()).to(uv.device)


footprint = qd.tq.footprint_bias


def predictions(d,wa,pool,banks,bundle,device):
    forests,h,heads = bundle
    f = features(d,wa,pool,h)
    preds = {}
    for models,state,keys in zip(forests,("wa","dino"),(BASE_SEEDS,ALT_SEEDS),strict=True):
        for key,model in zip(keys,models,strict=True):
            preds[key] = old.predict(model,views(f[state]))
        preds[state+"_tree_mean"] = average([preds[k] for k in keys])
    for name,(state,visual) in ORDER.items():
        nets,norm = heads[name]
        with patch.object(qd.tq,"footprint_bias",stable_bias):
            block = qd.Inputs(f[state],norm,banks[visual],d["token"],device)
        runs = qt.forecast(nets,block)
        del block
        preds[name] = average([runs[name+"_"+str(seed)] for seed in SEEDS])
        if name in ("wa_attention","attention"):
            preds.update(runs)
    proposals = {k:old.propose(d["paths"],*v,"replan",None) for k,v in preds.items()}
    return preds,proposals


def diagnostics(d,preds,options,cuts):
    metrics = qt.holdout(d,preds,options,cuts)
    h = d["hard"]
    labels = (h[:,1:]<h[:,:1]-1.e-10).any(-1).ravel()
    for name,(now,_) in preds.items():
        p = now[:,1:,1:5].max(-1).ravel()
        metrics[name].update(auroc=float(roc_auc_score(labels,p)),ap=float(average_precision_score(labels,p)))
    return metrics


def setup():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(reuse):
    sig = refs()
    device = setup()
    banks,pool = resources()
    data = old.load_train()
    fit,cal,test = [data[k] for k in ("fit","cal","test")]
    assert [len(x["token"]) for x in (fit,cal,test)]==[791,175,183]
    wa = qd.env()
    print("verified packets",len(pool),device,flush=True)
    if (OUT/"locked.json").exists():
        raise FileExistsError("Encoder comparison already locked")
    if not reuse:
        raw,loss = train(fit,wa,pool,banks,device)
        write(OUT/"trained.json",dict(model=sha(OUT/"readouts.pkl"),refs=sig,losses=loss))
        first = predictions(cal,wa,pool,banks,prepare(raw,device),device)[0]
        del raw
    meta = read(OUT/"trained.json")
    assert meta["refs"]==sig and meta["model"]==sha(OUT/"readouts.pkl")
    bundle = load(device)
    values,proposals = predictions(cal,wa,pool,banks,bundle,device)
    if reuse:
        first = predictions(cal,wa,pool,banks,load(device),device)[0]
    err = max(float(abs(a-b).max()) for k in values for a,b in zip(first[k],values[k],strict=True))
    assert err < 1.e-6, err
    cuts = {k:tv.calibrate(v,cal["hard"],cal["q"][:,:,0]) for k,v in proposals.items()}
    check = old.status(cal,proposals,cuts)
    assert not any(v["lost"] for v in check.values())
    prior = read(PRIOR/"repeat/locked.json")["thresholds"]
    for key,tag in zip((*BASE_SEEDS,"wa_tree_mean"),(*SEEDS,"mean"),strict=True):
        assert abs(cuts[key]-prior["blind_"+str(tag)])<1.e-9
    recalibration = {}
    for key,v in read(B/"locked.json")["thresholds"].items():
        if key.startswith("attention"):
            recalibration[key] = cuts["wa_"+key]-v
            assert abs(recalibration[key])<.001, recalibration
    assert sig==refs()
    write(OUT/"locked.json",dict(refs=sig,model=meta["model"],trained=sha(OUT/"trained.json"),
        context=read(OUT/"context.json")["data"],thresholds=cuts,calibration=check,readback=err,
        geometry="CPU deterministic projection for inference",wa_threshold_deltas=recalibration,
        seeds=SEEDS,hidden_seeds=ht.SEEDS,hidden_epochs=ht.EPOCHS,epochs=qt.EPOCHS,batch=qt.BATCH,
        tree_seed=old.SEED,device=str(device),torch=str(torch.__version__)))
    print("locked",cuts,flush=True)
    preds,props = predictions(test,wa,pool,banks,bundle,device)
    metrics = diagnostics(test,preds,props,cuts)
    write(OUT/"holdout.json",dict(arms=metrics,locked=sha(OUT/"locked.json")))
    for k in ("baseline","dino_tree",*ORDER):
        print(k,{n:round(metrics[k][n],5) for n in ("auroc","wrong_pass","mae","fixed_A")},flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--reuse",action="store_true")
    with threadpool_limits(limits=1,user_api="blas"):
        main(cli.parse_args().reuse)
