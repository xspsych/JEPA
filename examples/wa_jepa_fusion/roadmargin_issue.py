"""Apply a bounded visual margin to frozen counterfactual utilities. No map labels here."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import gsroad_eval as ev

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from qinmeng_worldmodel import road_margin as rm, failure_world as fw

GS=ev.OUT
OUT=GS.parent/"roadmargin-v1"
BASE=GS.parent/"failure70-v1"
VIEWS=("A8","B8","C8")
BANDS={"20":.20,"30":.30,"50":.50,"adaptive":None}
sha=ev.sha


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def verified(path):
    assert sha(path)==read(path.with_suffix(".json"))["data"]
    return np.load(path,allow_pickle=False)


def align(tokens,requested):
    ix={t:i for i,t in enumerate(tokens)}
    assert len(ix)==len(tokens) and len(set(requested))==len(requested)
    return np.array([ix[t] for t in requested],dtype=int)


def poses(name,tokens):
    with verified(OUT/(name+".npz")) as p:
        xy=p["xy"][align(p["token"],tokens)]
    assert xy.shape==(len(tokens),25,41,4,2)
    return ev.Sample(xy,(-4.,-24.),.5,(128,112))


def evidence(fields,arm,label):
    band=BANDS[label]
    if band is None:
        band=rm.adaptive_buffer(fields[arm],fields["A8"])
    return rm.assess(fields[arm],band)


def decisions(paths,forecast,history,fields,complete):
    cut=read(BASE/"locked.json")["cuts"]["cf"]
    risk=forecast["risk"]
    proposal=fw.propose(paths,forecast["cf_joint"],risk)
    reference=np.where(history,history,proposal.select(cut))
    assert complete.shape==proposal.eligible.shape
    free=history==0
    # If any candidate would require extrapolation, leave the entire comparison untouched.
    usable=complete.all(1)
    allowed=proposal.eligible
    alt=allowed.copy()
    alt[:,0]=False
    result={"cf":reference}
    checks={}
    for view in VIEWS[1:]:
        for label in BANDS:
            arm=view+"_"+label
            e=evidence(fields,view,label)
            action=rm.rerank(proposal.utility,allowed,e.cost,cut)
            selected=np.where(usable & free,action,reference)
            changed=reference!=selected
            added=(selected!=0)&free
            assert (risk[np.where(added)[0],selected[added]]<=fw.LIMIT).all()
            assert not np.any(changed & (~free | ~usable))
            result[arm]=selected
            ix=np.arange(len(selected))
            ref_alarm=e.review[ix,reference]
            lower=(alt & (e.cost<e.cost[:,0,None])).any(1)
            checks[arm]=dict(free=int(free.sum()),feasible=int((free & alt.any(1)).sum()),
                covered=int(usable.sum()),covered_free=int((usable&free).sum()),threshold=cut,
                added=int(added.sum()),changed_vs_cf=int(changed.sum()),
                flagged_cf=int((ref_alarm&usable).sum()),
                flagged_free=int((ref_alarm&usable&free).sum()),
                lower_penalty_feasible_free=int((lower&usable&free).sum()),
                changed_tokens_index=np.where(changed)[0].tolist())
    return result,checks


def issue(suffix):
    folder,prior=OUT/suffix,BASE/suffix
    folder.mkdir(exist_ok=True)
    src=prior/"issued.json"
    signed=read(BASE/"signatures.json")
    for f in (src,BASE/"locked.json"):
        assert sha(f)==signed[f.relative_to(BASE).as_posix()]
    data=read(src)
    paths=[(prior/f).resolve() for f in data["refs"]]
    assert all(sha(f)==v for f,v in zip(paths,data["refs"].values(),strict=True))
    rows=data["rows"]
    tokens=list(rows)
    def base(arm):
        return np.array([row["choices"][arm]["action"] for row in rows.values()])
    sample=poses("eval_poses",tokens)
    valid=sample.inside.all((2,3))
    with verified(OUT/"panel_predictions.npz") as p:
        ids=align(p["token"],tokens)
        # Invalid values cannot influence a decision. All such windows revert to cf.
        fields={k:np.nan_to_num(sample(p[k][ids])) for k in VIEWS}
    with np.load(prior/"predicted.npz",allow_pickle=False) as forecast:
        np.testing.assert_array_equal(forecast["token"],tokens)
        a=np.asarray([row["paths"] for row in rows.values()])
        picked,checks=decisions(a,forecast,base("history"),fields,valid)
        np.testing.assert_array_equal(picked.pop("cf"),base("cf"))
        init=forecast["prior"]
        for name,actions in picked.items():
            np.testing.assert_array_equal(actions[init!=0],init[init!=0])
            data["arms"].append(name)
            for r,i in zip(rows.values(),actions,strict=True):
                r["choices"][name]={"action":int(i)}
    data["gate"].update(checks)
    data["visual_coverage"]=dict(windows=len(tokens),complete=int(valid.all(1).sum()),
        invalid_candidates=int((~valid).sum()),fallback=[t for t,ok in zip(tokens,valid.all(1)) if not ok])
    paths.extend([src,BASE/"signatures.json",Path(__file__),Path(rm.__file__),Path(ev.__file__),Path(fw.__file__),
                  OUT/"PROTOCOL.md",OUT/"panel_predictions.npz",OUT/"panel_predictions.json",
                  OUT/"eval_poses.npz",OUT/"eval_poses.json"])
    data["refs"]={Path(os.path.relpath(f.resolve(),folder)).as_posix():sha(f) for f in paths}
    print(suffix or "main",data["visual_coverage"],{k:v["changed_vs_cf"] for k,v in checks.items()},flush=True)
    return data


if __name__=="__main__":
    panels={s:issue(s) for s in ("","panel")}
    for s,data in panels.items():
        save(OUT/s/"issued.json",data)
    save(OUT/"signatures.json",{f:sha(OUT/f) for f in ("issued.json","panel/issued.json")})
