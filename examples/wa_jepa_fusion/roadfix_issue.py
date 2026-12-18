"""Causal choices for the locked road ablation. Never read diagnostic action outcomes."""
from pathlib import Path
import os
from threadpoolctl import threadpool_limits
from roadfix_train import (OUT,BASE,ADV,ARMS,OLD_CUT,VIEWS,rt,fw,align,np,joblib,
                          sha,verified,check,read,save,previous)


def estimates(view,d,paths,lock):
    spec=lock["models"][view]
    file=OUT/spec["file"]
    assert sha(file)==spec["sha"]
    forest=joblib.load(file)
    assert tuple(m.random_state for m in forest)==rt.SEEDS
    raw,repair,value=rt.infer(forest,rt.describe(d,paths))
    return dict(raw=raw,repair=repair,risk=rt.calibrate_probability(raw,lock["curves"][view]),value=value)


def prepare(tag,locked):
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    prior=BASE/tag
    src=prior/"issued.json"
    signed=read(BASE/"signatures.json")
    assert sha(src)==signed[src.relative_to(BASE).as_posix()]
    info=read(src)
    check({os.path.relpath(prior/name,OUT):h for name,h in info["refs"].items()})
    rows=info["rows"]
    tokens=list(rows)
    paths=np.asarray([r["paths"] for r in rows.values()])
    base=previous((prior/"predicted.npz").relative_to(BASE).as_posix(),tokens)
    ref=fw.propose(paths,base["joint"],base["risk"])
    actions=lambda key: np.asarray([r["choices"][key]["action"] for r in rows.values()])
    anchor=actions("cf")
    history=actions("history")
    np.testing.assert_array_equal(anchor,np.where(history,history,ref.select(OLD_CUT)))
    bank=dict(token=np.array(tokens),cf=anchor)
    choices={}
    with verified(OUT/"inputs.npz") as z:
        ix=align(z["token"],tokens)
        complete=z["valid"][ix].all(1)
        bank["complete"]=complete
        free=(anchor==0)&complete
        for view in VIEWS:
            fields=z[view][ix]
            assert np.isfinite(fields[complete]).all()
            # Do not infer on clipped or padded fields. Entire invalid windows retain cf.
            subset=estimates(view,fields[complete],paths[complete],locked)
            pred={k:np.zeros(anchor.shape+(25,)) for k in subset}
            for k,v in subset.items():
                pred[k][complete]=v
                bank[view+"_"+k]=pred[k]
            for mode in rt.MODES:
                arm=view+"_"+mode
                prop=rt.revised(mode,paths,base,pred["risk"],pred["value"])
                cut=locked["cuts"][arm]
                pick=rt.anchored(prop,cut,anchor,complete)
                active=pick!=anchor
                idx=np.where(active)[0],pick[active]
                assert not (active&~free).any()
                assert prop.eligible[idx].all() and np.all(base["student"][idx]<=fw.LIMIT)
                assert (base["wa"][idx][:,[0,2,3]]<=fw.LIMIT).all()
                if mode=="value":
                    np.testing.assert_array_equal(prop.eligible,ref.eligible)
                if mode=="risk":
                    np.testing.assert_array_equal(prop.utility,ref.utility)
                choices[arm]=pick
                bank[arm+"_allowed"]=prop.eligible&complete[:,None]
                bank[arm+"_utility"]=prop.utility
                bank[arm+"_old"]=rt.anchored(prop,OLD_CUT,anchor,complete)
                info["gate"][arm]=dict(threshold=cut,free=int(free.sum()),
                    eligible=int((free&prop.eligible[:,1:].any(1)).sum()),
                    changed=int(active.sum()),old_threshold_changes=int((bank[arm+"_old"]!=anchor).sum()))
    for arm in ARMS:
        info["arms"].append(arm)
        for row,k in zip(rows.values(),choices[arm],strict=True):
            row["choices"][arm]=dict(action=int(k))
    info["fallback"]=[t for t,b in zip(tokens,complete,strict=True) if not b]
    dest=folder/"predicted.npz"
    with dest.open("xb") as stream:
        np.savez_compressed(stream,**bank)
    files=[prior/name for name in info["refs"]]+[src,prior/"predicted.npz",BASE/"signatures.json",
           ADV/tag/"predicted.npz",ADV/tag/"issued.json",OUT/"locked.json",dest,Path(__file__)]
    files.extend(OUT/k for k in locked["refs"])
    info["refs"]={Path(os.path.relpath(f.resolve(),folder)).as_posix():sha(f) for f in files}
    print(tag or "main",len(tokens),len(info["fallback"]),{k:int((v!=anchor).sum()) for k,v in choices.items()},flush=True)
    return info


def main():
    lock=read(OUT/"locked.json")
    check(lock["refs"])
    packets={tag:prepare(tag,lock) for tag in ("","panel")}
    for tag,value in packets.items():
        save(OUT/tag/"issued.json",value)
    save(OUT/"signatures.json",{k:sha(OUT/k) for k in
        ("locked.json","issued.json","panel/issued.json","predicted.npz","panel/predicted.npz")})


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
