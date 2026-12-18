"""Offline per-window label pack. Labels are never used in the replayed association process."""
from collections import defaultdict
from pathlib import Path
import json
import pickle
from unittest.mock import patch

import mem70_identity as audit
from mem70_identity import np,ROOT,sha,read,HIST,ROSTER,SOURCE,motion

OUT=audit.OUT/"association"
OBJECTS=audit.OUT/"objects.npz"
PREVIOUS=audit.OUT/"identity.json"
DATA=OUT/"labels.npz"
META=OUT/"labels.json"
SPLITS=("fit","cal","test")
SOLVE=motion.linear_sum_assignment


def strict_solver(cost):
    # social70_motion.matches passes -(1+IoU) at or above the 0.25 floor.
    # Apply the higher cutoff before assignment and remove all masked edges.
    valid=cost<=-1.50
    i,j=SOLVE(np.where(valid,cost,0.))
    accepted=valid[i,j]
    return i[accepted],j[accepted]


def project(frames,obs,poses,times):
    stamp=np.asarray([int(f["timestamp"]) for f in frames],np.int64)
    np.testing.assert_array_equal(times,((stamp-stamp[-1])*1.e-6).astype(np.float32))
    assert np.all(np.diff(stamp)>0) and (poses[-1]==0).all()
    raw=[]
    strict=[]
    centers=[]
    for frame,packet,pose in zip(frames,obs,poses,strict=True):
        # Use every original masked slot. No cross-view suppression or tracking.
        matches,_,truth=audit.attach(frame,packet,[],pose)
        with patch.object(motion,"linear_sum_assignment",strict_solver):
            harder,_,_=audit.attach(frame,packet,[],pose)
        raw.append(matches)
        strict.append(harder)
        centers.append(truth)
    ids={}
    ident=np.full((4,16),-1,np.int32)
    ident50=np.full_like(ident,-1)
    xy=np.zeros((4,16,2),np.float32)
    for group,output in ((raw,ident),(strict,ident50)):
        for j,matched in enumerate(group):
            for slot,track in sorted(matched.items()):
                assert track and obs[j,slot,9]==1. and track in centers[j]
                output[j,slot]=ids.setdefault(track,len(ids))
                if output is ident:
                    xy[j,slot]=centers[j][track]
            valid=output[j]>=0
            assert np.unique(output[j,valid]).size==valid.sum()
    np.testing.assert_array_equal(np.unique(ident[ident>=0]),np.arange(len(set(x for r in raw for x in r.values()))))
    assert np.all(xy[ident<0]==0.) and np.isfinite(xy).all()
    return ident,ident50,xy


def checks(tokens,traces,ident,ident50,xy,previous):
    idx={t:i for i,t in enumerate(tokens)}
    groups=defaultdict(list)
    for t,(row,packet,times,poses,tracks,chains,taken) in traces.items():
        i=idx[t]
        for k,chain in enumerate(chains):
            if len(chain)<2 or chain[-1][0]!=3:
                continue
            assert tracks[k,audit.sm.MISSED]==0.
            entry={}
            for field,y in (("raw",ident),("strict",ident50)):
                entry[field]=[int(y[i,j,s]) if y[i,j,s]>=0 else None for j,s in chain]
            if entry["raw"][-1] is not None:
                j,s=chain[-1]
                entry["position_error"]=float(np.linalg.norm(tracks[k,:2]-xy[i,j,s]))
            groups[row["split"]].append(entry)
    results={}
    for part,items in groups.items():
        baseline=previous["results"][part]["all"]
        main=audit.comparisons(items)
        strict=audit.comparisons(items,"strict")
        assert all(baseline[k]==v for k,v in main.items())
        distance=audit.error(items,"position_error")
        for k,value in distance.items():
            assert abs(value-baseline["position_error_m"][k])<1.e-5
        results[part]=dict(iou25=main,iou50=strict,position_error_m=distance)
    assert set(results)=={"test","cal"}
    test=results["test"]
    assert test["iou25"]["chains"]==1059
    for key,n,s in (("iou25",791,507),("iou50",518,365)):
        last=test[key]["previous_to_current"]
        assert (last["covered"],last["same"])==(n,s)
    return results


def main():
    previous=read(PREVIOUS)
    assert previous["source"]==sha(Path(audit.__file__))
    # Reproduce the frozen cal/test association histories before reading any annotations.
    traces,refs=audit.replay()
    refs[Path(audit.__file__).relative_to(ROOT).as_posix()]=previous["source"]
    refs[PREVIOUS.relative_to(ROOT).as_posix()]=sha(PREVIOUS)
    roster=read(ROSTER)
    assert sha(SOURCE)==roster["source"]
    samples=read(SOURCE)["samples"]
    assert roster["rows"]==[{k:r[k] for k in ("token","split","drive")} for r in samples]
    token=np.asarray([r["token"] for r in samples])
    split=np.asarray([r["split"] for r in samples])
    assert len(token)==len(set(token))==1149
    with np.load(OBJECTS,allow_pickle=False) as z,np.load(HIST,allow_pickle=False) as h:
        np.testing.assert_array_equal(z["token"][:1149],token)
        np.testing.assert_array_equal(h["token"],token)
        obs=z["objects"][:1149]
        times=z["time"][:1149]
        poses=h["ego"][:,:,4:7]
    assert obs.shape==(1149,4,16,10) and times.shape==(1149,4) and poses.shape==(1149,4,3)
    bylog=defaultdict(list)
    for n,r in enumerate(samples):
        bylog[Path(r["file"])].append((n,r["i"]))
    digest=read(HIST.with_suffix(".json"))["refs"]
    ident=np.full((1149,4,16),-1,np.int32)
    ident50=np.full_like(ident,-1)
    xy=np.zeros((1149,4,16,2),np.float32)
    seen=set()
    for path,entries in bylog.items():
        key=path.relative_to(ROOT).as_posix()
        assert sha(path)==digest[key]
        refs[key]=digest[key]
        with path.open("rb") as f:
            log=pickle.load(f)
        for n,i in entries:
            assert n not in seen and i>=3
            frames=log[i-3:i+1]
            assert len(frames)==4 and frames[-1]["token"]==token[n]
            ident[n],ident50[n],xy[n]=project(frames,obs[n],poses[n],times[n])
            seen.add(n)
        del log
    assert len(seen)==1149 and (xy[ident<0]==0.).all()
    valid=obs[...,9]==1.
    assert (ident[~valid]==-1).all() and (ident50[~valid]==-1).all()
    result=checks(token,traces,ident,ident50,xy,previous)
    groups={}
    drives=set()
    for name,expected in zip(SPLITS,(791,175,183),strict=True):
        mask=split==name
        assert mask.sum()==expected
        keys={r["drive"] for r in samples if r["split"]==name}
        assert drives.isdisjoint(keys)
        drives.update(keys)
        a,b=ident[mask],ident50[mask]
        groups[name]=dict(windows=expected,drives=sorted(keys),detections=int(valid[mask].sum()),
                          matched25=int((a>=0).sum()),matched50=int((b>=0).sum()),
                          strict_disagrees_with_primary=int(((b>=0)&(b!=a)).sum()),
                          token_digest=hash_tokens(token[mask]))
        print(name,groups[name],flush=True)
    assert len(drives)==19 and all(sha(ROOT/k)==v for k,v in refs.items())
    arrays=dict(token=token,ident=ident,xy=xy,ident50=ident50)
    OUT.mkdir(exist_ok=True,parents=True)
    if not DATA.exists():
        with DATA.open("xb") as f:
            np.savez_compressed(f,**arrays)
    with np.load(DATA,allow_pickle=False) as z:
        assert set(z.files)==set(arrays)
        for k,v in arrays.items():
            np.testing.assert_array_equal(z[k],v)
            assert z[k].dtype==v.dtype
    report=dict(source=sha(Path(__file__)),data=sha(DATA),refs=refs,windows=len(token),groups=groups,
                shapes={k:list(v.shape) for k,v in arrays.items()},dtypes={k:str(v.dtype) for k,v in arrays.items()},
                order="gsroad-v1/roster.json, four chronological exposures through the cutoff, original objects.npz slots.",
                match="Independent per exposure, vehicles only, one-to-one Hungarian matching against projected 3D boxes. Use masked detections before cross-camera suppression.",
                ident="IoU >= 0.25. Local track codes assigned in order of first exposure and slot, beginning at zero. -1 is unavailable and never a negative label.",
                ident50="IoU >= 0.50, re-solved from scratch, same track codes as primary within each window. Strict-only track codes appended.",
                xy="GT vehicle center metres in current rear-axle coordinates (forward, left). Defined for ident>=0 only, zero otherwise. Do not substitute ident50 for ident when interpreting xy.",
                scope="Diagnostic and offline supervision only. No identities are shared between windows. Fit, cal and test are disjoint by drive. Never supply labels to a deployed tracker.",
                audit=result)
    text=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if META.exists():
        assert META.read_bytes()==text
    else:
        with META.open("xb") as f:
            f.write(text)
    print("verified",report["data"],result["test"]["iou25"]["previous_to_current"],flush=True)


def hash_tokens(tokens):
    import hashlib
    return hashlib.sha256(json.dumps(tokens.tolist(),separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    main()
