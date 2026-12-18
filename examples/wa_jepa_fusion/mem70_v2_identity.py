"""Offline paired diagnostics of frozen tracker outputs. No score or association decisions."""
from collections import defaultdict
import json
from pathlib import Path

import mem70_identity as old
from mem70_identity import LAB,ROOT,HIST,ROSTER,sm,read,sha,np

V1=old.OUT
V2=LAB/"mem70-v2"
OUTPUT=V2/"identity.json"
LABELS=V1/"association/labels.npz"
GROUPS=("test","cal","fit")
METRICS=("previous_to_current","first_to_current","all_measurements")


def ratio(a,b):
    return a/b if b else None


def sources():
    files=[ROSTER,Path(old.__file__),Path(sm.__file__),V2/"PROTOCOL.md",V1/"identity.json"]
    for p in [V1/"objects.npz",V1/"cache.npz",V2/"cache.npz",HIST,LABELS]:
        f=p.with_suffix(".json")
        assert read(f)["data"]==sha(p),p
        files.extend([p,f])
    assert read(V1/"identity.json")["source"]==sha(Path(old.__file__))
    assert read(LABELS.with_suffix(".json"))["refs"][Path(sm.__file__).relative_to(ROOT).as_posix()]==sha(Path(sm.__file__))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def replay():
    roster=read(ROSTER)["rows"]
    n=len(roster)
    wanted=[r["token"] for r in roster]
    assert len(set(wanted))==n==1149
    with np.load(V1/"objects.npz",allow_pickle=False) as p:
        tokens=p["token"]
        obs,times=p["objects"][:n],p["time"][:n]
    assert len(set(tokens))==len(tokens)==2151 and tokens[:n].tolist()==wanted
    with np.load(HIST,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"],wanted)
        scene=np.concatenate([z["ego"],z["camera"].reshape(n,4,192)],axis=-1)
    with np.load(V1/"cache.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"],tokens)
        prior=z["tracks"][:n]
        ema=z["ema"][:n]
    with np.load(V2/"cache.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"],tokens)
        tracks=z["tracks"][:n]
        chains=z["chains"][:n]
    assert prior.shape==tracks.shape==(n,16,16) and chains.shape==(n,16,4)
    assert np.issubdtype(chains.dtype,np.integer) and ((chains>=-1)&(chains<16)).all()
    assert np.isfinite(tracks).all() and np.isin(tracks[...,9],[0.,1.]).all()
    assert (np.diff(times,axis=1)>0.).all() and (times[:,-1]==0.).all()
    predecessors=np.full((n,16,4),-1,int)
    for i in range(n):
        state,paths,_=old.lineage(obs[i],times[i],scene[i])
        np.testing.assert_array_equal(state.tracks.astype(np.float32),prior[i])
        np.testing.assert_array_equal((state.ema-scene[i,-1]).astype(np.float32),ema[i])
        for k,p in enumerate(paths):
            for j,slot in p:
                predecessors[i,k,j]=slot
    return roster,obs,times,[(prior,predecessors),(tracks,chains)]


def measured(tracks,chains,obs):
    """Use the source detection, never the output track rank, as the pair key."""
    table={}
    valid=tracks[:,:,9]==1.
    np.testing.assert_array_equal((chains>=0).any(-1),valid)
    np.testing.assert_array_equal(chains[:,:,3]>=0,valid&(tracks[:,:,sm.MISSED]==0))
    for i in range(len(tracks)):
        used=set()
        for k in np.flatnonzero(valid[i]):
            ticks=np.flatnonzero(chains[i,k]>=0)
            seq=tuple((int(t),int(chains[i,k,t])) for t in ticks)
            assert not set(seq)&used
            used.update(seq)
            assert all(obs[i,j,s,9]==1. for j,s in seq)
            if seq[-1][0]!=3:
                continue
            slot=seq[-1][1]
            assert (i,slot) not in table
            np.testing.assert_allclose(tracks[i,k,3:10],obs[i,3,slot,3:10],rtol=0.,atol=1.e-6)
            table[i,slot]=(seq,tracks[i,k,sm.VX:sm.VY+1].astype(float))
    return table


def assess(table,labels):
    scored={}
    for key,(seq,velocity) in table.items():
        if len(seq)<2:
            continue
        i,slot=key
        ids=[int(labels[i,j,s]) for j,s in seq]
        last=ids[-1]
        def pair(k):
            return last==ids[k] if min(last,ids[k])>=0 else None
        scored[key]=dict(previous_to_current=pair(-2),first_to_current=pair(0),
                         all_measurements=(len(set(ids))==1 if min(ids)>=0 else None),
                         current_labeled=last>=0,recovered=seq[-2][0]<2,source=seq[-2])
    return scored


def counts(found):
    same=sum(found)
    return dict(covered=len(found),same=same,switched=len(found)-same,agreement=ratio(same,len(found)))


def summarize(scored,keys,measured_keys):
    linked=keys&scored.keys()
    summary=dict(measured=len(measured_keys&keys),chains=len(linked),
                 current_labeled=sum(scored[k]["current_labeled"] for k in linked))
    for name in METRICS:
        vals=[scored[k][name] for k in linked if scored[k][name] is not None]
        summary[name]=dict(**counts(vals),coverage=ratio(len(vals),len(linked)))
    return summary


def paired(a,b,keys,metric):
    x={k:a[k][metric] for k in keys&a.keys() if a[k][metric] is not None}
    y={k:b[k][metric] for k in keys&b.keys() if b[k][metric] is not None}
    common=x.keys()&y.keys()
    same=sum(x[k] and y[k] for k in common)
    lost=sum(x[k] and not y[k] for k in common)
    gained=sum(not x[k] and y[k] for k in common)
    wrong=len(common)-same-lost-gained
    assert min(same,lost,gained,wrong)>=0
    return dict(both_checkable=len(common),old_same=same+lost,new_same=same+gained,
                old_agreement=ratio(same+lost,len(common)),new_agreement=ratio(same+gained,len(common)),
                both_same=same,both_switched=wrong,fixed=gained,regressed=lost,
                old_only=counts([x[k] for k in x.keys()-common]),
                new_only=counts([y[k] for k in y.keys()-common]),
                net_correct=sum(y.values())-sum(x.values()),same_previous_source=sum(a[k]["source"]==b[k]["source"] for k in common))


def compare(keys,tables,scored):
    a,b=scored
    common=keys&a.keys()&b.keys()
    return dict(raw_current=len(keys),old=summarize(a,keys,tables[0].keys()),
                new=summarize(b,keys,tables[1].keys()),
                both_linked=len(common),old_linked_only=len((keys&a.keys())-common),
                new_linked_only=len((keys&b.keys())-common),
                paired={name:paired(a,b,keys,name) for name in METRICS})


def error_summary(values):
    if not len(values):
        return dict(n=0)
    x=np.asarray(values,dtype=float)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p90=float(np.quantile(x,.9)))


def speeds(v,truth):
    if not len(truth):
        return dict(n=0)
    speed=np.linalg.norm(v,axis=1)
    target=np.linalg.norm(truth,axis=1)
    return dict(n=len(v),vector_error_mps=error_summary(np.linalg.norm(v-truth,axis=1)),
                speed_error_mps=error_summary(abs(speed-target)),
                predicted_static=int((speed<=.3).sum()),predicted_moving=int((speed>=1.).sum()),
                predicted_uncertain=int(((speed>.3)&(speed<1.)).sum()))


def velocity_pairs(keys,table,scored,ident,xy,times):
    """Use the identical GT interval for both estimates even if assignment intervals differ."""
    out={}
    for i,slot in keys:
        identity=ident[i,3,slot]
        if identity<0:
            continue
        for j in (2,1,0):
            prior=np.flatnonzero(ident[i,j]==identity)
            if len(prior):
                assert len(prior)==1
                dt=float(times[i,3])-float(times[i,j])
                out[i,slot]=(xy[i,3,slot].astype(float)-xy[i,j,prior[0]])/dt
                break
    def comparison(pairs):
        selected=sorted(pairs&out.keys())
        if not selected:
            return dict(n=0)
        truth=np.stack([out[k] for k in selected])
        v0,v1=[np.stack([t[k][1] for k in selected]) for t in table]
        speed=np.linalg.norm(truth,axis=1)
        def compare_on(mask):
            return dict(n=int(mask.sum()),old=speeds(v0[mask],truth[mask]),new=speeds(v1[mask],truth[mask]),
                        zero=speeds(np.zeros_like(truth[mask]),truth[mask]))
        return dict(n=len(selected),all=compare_on(speed>=0.),stationary=compare_on(speed<=.3),
                    moving=compare_on(speed>=1.),ambiguous=compare_on((speed>.3)&(speed<1.)))
    a,b=scored
    both=keys&a.keys()&b.keys()
    checkable={k for k in both if all(s[k]["previous_to_current"] is not None for s in scored)}
    correct={k for k in checkable if all(s[k]["previous_to_current"] for s in scored)}
    return dict(common_measured=comparison(keys&table[0].keys()&table[1].keys()),
                common_linked=comparison(both),common_checkable=comparison(checkable),common_correct=comparison(correct))


def own_velocity(keys,table,score,xy,times):
    target=[]
    prediction=[]
    for key in sorted(keys&score.keys()):
        if not score[key]["previous_to_current"]:
            continue
        i,slot=key
        j,past=score[key]["source"]
        dt=float(times[i,3])-float(times[i,j])
        target.append((xy[i,3,slot].astype(float)-xy[i,j,past])/dt)
        prediction.append(table[key][1])
    if not target:
        return dict(n=0)
    target=np.stack(target)
    return dict(n=len(target),estimated=speeds(np.stack(prediction),target),
                zero=speeds(np.zeros_like(target),target))


def subset(keys,tables,scored,obs):
    near={k for k in keys if np.linalg.norm(obs[k[0],3,k[1],:2].astype(float))<20.}
    a,b=scored
    ra={k for k in keys&a.keys() if a[k]["recovered"]}
    rb={k for k in keys&b.keys() if b[k]["recovered"]}
    answer={label:compare(keep,tables,scored) for label,keep in
            (("all",keys),("near",near),("far",keys-near),("both_recovered",ra&rb),
             ("old_recovery_cohort",ra),("new_recovery_cohort",rb))}
    answer["recovered"]=dict(old=summarize(a,ra,tables[0].keys()),new=summarize(b,rb,tables[1].keys()))
    return answer


def main():
    refs=sources()
    roster,obs,times,versions=replay()
    tables=[measured(t,c,obs) for t,c in versions]
    # The two prediction maps are now fixed and there is no further tracker execution.
    with np.load(LABELS,allow_pickle=False) as p:
        np.testing.assert_array_equal(p["token"],[r["token"] for r in roster])
        ident,strict,xy=p["ident"],p["ident50"],p["xy"]
    prior=read(LABELS.with_suffix(".json"))["audit"]
    baseline=read(V1/"identity.json")["results"]
    scored=[assess(t,ident) for t in tables]
    stricter=[assess(t,strict) for t in tables]
    groups=defaultdict(set)
    drives=defaultdict(set)
    for i,row in enumerate(roster):
        for slot in np.flatnonzero(obs[i,3,:,9]==1.):
            key=(i,int(slot))
            groups[row["split"]].add(key)
            drives[row["drive"]].add(key)
    results={}
    for name,n in zip(GROUPS,(183,175,791),strict=True):
        assert sum(r["split"]==name for r in roster)==n
        keys=groups[name]
        main_groups=subset(keys,tables,scored,obs)
        sensitivity=subset(keys,tables,stricter,obs)
        if name in prior:
            for label,group in (("iou25",main_groups),("iou50",sensitivity)):
                actual=group["all"]["old"]
                assert all(actual[k]==v for k,v in prior[name][label].items()),(name,label,actual)
            for section in ("near","far","recovered"):
                assert main_groups[section]["old"]["previous_to_current"]==baseline[name][section]["previous_to_current"]
        near={k for k in keys if np.linalg.norm(obs[k[0],3,k[1],:2].astype(float))<20.}
        speed_by_group={}
        for group,selection in (("all",keys),("near",near),("far",keys-near)):
            speed_by_group[group]=velocity_pairs(selection,tables,scored,ident,xy,times)
        speed_by_group["own_correct"]={v:own_velocity(keys,t,s,xy,times) for v,t,s in zip(("old","new"),tables,scored,strict=True)}
        if name in baseline:
            assert abs(speed_by_group["own_correct"]["old"]["estimated"]["vector_error_mps"]["mean"]-
                       baseline[name]["all"]["velocity_vector_error_mps"]["mean"])<1.e-5
        bydrive={}
        for d in sorted({r["drive"] for r in roster if r["split"]==name}):
            sub=keys&drives[d]
            summary=velocity_pairs(sub,tables,scored,ident,xy,times)
            bydrive[d]=dict(windows=sum(r["drive"]==d for r in roster),all=compare(sub,tables,scored),
                            near=compare(sub&near,tables,scored),far=compare(sub-near,tables,scored),
                            iou50=compare(sub,tables,stricter),velocity_common_measured=summary["common_measured"])
        results[name]=dict(windows=n,**main_groups,iou50=sensitivity,velocity=speed_by_group,drives=bydrive)
        print(name,"old/new",*(main_groups["all"][v]["previous_to_current"] for v in ("old","new")),
              "common",main_groups["all"]["paired"]["previous_to_current"],flush=True)
    assert all(sha(ROOT/name)==v for name,v in refs.items())
    report=dict(source=sha(Path(__file__)),refs=refs,results=results,
        definitions=dict(
            population="NAVTrain only. First reconstruct legacy links and verify terminal tracks and EMA before comparing against labels. No inference changes.",
            pair="Token and original final-frame objects.npz slot. Output table ranks may change. Include only actual final measurements, never propagated tracks.",
            linked="At least two measured detections including the final one. Unknown labels do not count as mistakes. Report coverage relative to linked chains.",
            checks="Latest previous measurement vs final, earliest vs final, all measured nodes. IoU 0.25 by default. IoU 0.50 is a separate one-to-one projection sensitivity analysis.",
            paired="Intersection where each version has labels for its own endpoints. Previous raw slots may differ. fixed and regressed concern this intersection only. net_correct uses each full set.",
            recovery="Last measured predecessor is older than tick 2 with final tick 3. Recovered counts are variant specific, cohorts and intersection are given separately.",
            range="Distance to immutable original observed center at the final exposure. Near <20 m. Far >=20 m.",
            velocity="Only primary IoU 0.25 positions. Both estimates compared with the same GT displacement to the nearest prior same labeled raw detection divided by exposure time. own_correct separately uses each track's two latest correctly linked measurements.",
            motion="GT or estimated speed <=0.3 m/s stationary, >=1.0 m/s moving, otherwise ambiguous. Zero denotes a zero velocity vector.",
            limits="Projected IDs are approximate, multiple windows can overlap. This is a diagnostic on previously used splits, not independent validation or official tracking metrics."))
    payload=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if OUTPUT.exists():
        assert OUTPUT.read_bytes()==payload
    else:
        with OUTPUT.open("xb") as f:
            f.write(payload)


if __name__=="__main__":
    main()
