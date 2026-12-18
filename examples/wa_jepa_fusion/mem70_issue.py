"""Replay calibration, freeze all six policy decisions, and export unlabelled test forecasts."""
from pathlib import Path
import os
from threadpoolctl import threadpool_limits

from mem70_train import (OUT,BASE,ADV,torch,np,mw,fw,rt,read,save,sha,verify,load,previous,plan,
                         OLD_CUT,DEVICE,get_rows,shuffle_indices,calibrated,digest)


@torch.inference_mode()
def infer(name,lock,arrays):
    x=[torch.as_tensor(a,device=DEVICE) for a in arrays]
    output=[]
    for item in lock["records"][name]:
        f=OUT/"models"/item["path"]
        assert sha(f)==item["sha"]
        net=mw.Readout(x[0].shape[1]).eval().to(DEVICE)
        net.load_state_dict(torch.load(f,map_location=DEVICE,weights_only=True))
        with torch.autocast(DEVICE,dtype=torch.bfloat16):
            raw=net(*x)
        output.append(mw.predict(raw.float()).cpu().numpy())
    probs=np.stack(output)
    assert len(output)==len(mw.SEEDS) and np.isfinite(probs).all() and probs.min()>=0 and probs.max()<=1
    return probs


def test_forecast(cache,lock):
    t,split,drive=get_rows()
    p=shuffle_indices(drive)
    c,te=[np.flatnonzero(split==k) for k in ("cal","test")]
    d=dict(token=t[te])
    with np.load(OUT/"cal.npz") as prev:
        np.testing.assert_array_equal(prev["token"],t[c])
        for name in lock["records"]:
            actual=infer(name,lock,mw.design(cache,name,c,p))
            np.testing.assert_array_equal(actual,prev[name])
            d[name]=infer(name,lock,mw.design(cache,name,te,p))
    return d


def issue(suffix,cache,token,complete,lock):
    prior=BASE/suffix
    folder=OUT/suffix
    folder.mkdir(exist_ok=True)
    src=prior/"issued.json"
    assert sha(src)==read(BASE/"signatures.json")[src.relative_to(BASE).as_posix()]
    packet=read(src)
    verify({str(prior/k):h for k,h in packet["refs"].items()})
    rows=packet["rows"]
    tokens=list(rows)
    position={t:i for i,t in enumerate(token)}
    ids=np.array([position[t] for t in tokens])
    known=complete[ids]
    paths=np.asarray([r["paths"] for r in rows.values()])
    base=previous((prior/"predicted.npz").relative_to(BASE).as_posix(),tokens)
    orig=fw.propose(paths,base["joint"],base["risk"])
    def actions(key):
        return np.asarray([row["choices"][key]["action"] for row in rows.values()])
    cf,history=actions("cf"),actions("history")
    np.testing.assert_array_equal(cf,np.where(history,history,orig.select(OLD_CUT)))
    out=dict(token=np.asarray(tokens),cf=cf,complete=known)
    free=known&(cf==0)
    for name in mw.POLICY:
        preds=infer(name,lock,mw.design(cache,name,ids[known]))
        p=np.zeros((len(ids),25,mw.WIDTH+3),float)
        p[known]=preds.astype(float).mean(0)
        curve=lock["curves"][name]
        prop=plan(paths,base,p,curve)
        cut=lock["cuts"][name]
        chosen=rt.anchored(prop,cut,cf,known)
        active=chosen!=cf
        j=np.flatnonzero(active)
        k=chosen[j]
        road=calibrated(p,curve)
        assert not (active&~free).any()
        assert (base["student"][j,k]<=fw.LIMIT).all()
        assert (base["wa"][j,k][:,[0,2,3]]<=fw.LIMIT).all() and (road[j,k]<=fw.LIMIT).all()
        # Mask unavailable predictions so a fallback cannot be counted as evidence.
        p[~known]=np.nan
        out[name+"_forecast"]=p
        out[name+"_risk"]=np.where(known[:,None],road,np.nan)
        out[name+"_allowed"]=prop.eligible&known[:,None]
        out[name+"_utility"]=np.where(known[:,None],prop.utility,np.nan)
        out[name+"_old"]=rt.anchored(prop,OLD_CUT,cf,known)
        packet["arms"].append(name)
        for row,i in zip(rows.values(),chosen,strict=True):
            row["choices"][name]=dict(action=int(i))
        packet["gate"][name]=dict(threshold=cut,free=int(free.sum()),changed=int(active.sum()),
           eligible=int((free&prop.eligible[:,1:].any(1)).sum()),
           old_threshold_changes=int((out[name+"_old"]!=cf).sum()))
    packet["fallback"]=[t for t,b in zip(tokens,known,strict=True) if not b]
    files=[prior/k for k in packet["refs"]]+[src,prior/"predicted.npz",BASE/"signatures.json",
          ADV/suffix/"predicted.npz",ADV/suffix/"issued.json",OUT/"locked.json",Path(__file__)]
    files.extend(OUT/k for k in lock["refs"])
    packet["refs"]={Path(os.path.relpath(f.resolve(),folder)).as_posix():sha(f) for f in files}
    print(suffix or "main",len(tokens),len(packet["fallback"]),{k:packet["gate"][k]["changed"]
        for k in mw.POLICY},flush=True)
    return packet,out


def run():
    lock=read(OUT/"locked.json")
    verify(lock["refs"])
    with load(OUT/"cache.npz") as z,np.load(OUT/"norm.npz") as stats:
        token=z["token"]
        complete=z["complete"]
        data=mw.normalize(z,stats)
    test=test_forecast(data,lock)
    packets={s:issue(s,data,token,complete,lock) for s in ("","panel")}
    with (OUT/"test.npz").open("xb") as f:
        np.savez_compressed(f,**test)
    for suffix,(packet,pred) in packets.items():
        file=OUT/suffix/"predicted.npz"
        with file.open("xb") as f:
            np.savez_compressed(f,**pred)
        packet["refs"]["predicted.npz"]=sha(file)
        save(OUT/suffix/"issued.json",packet)
    save(OUT/"signatures.json",digest([OUT/k for k in ("locked.json","issued.json","panel/issued.json",
        "test.npz","predicted.npz","panel/predicted.npz")]))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        run()
