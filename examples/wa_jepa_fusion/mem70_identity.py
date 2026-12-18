"""Offline identity audit only. Replay all histories before accessing any box or track label."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

from collections import Counter, defaultdict
from pathlib import Path
import json
import pickle
import sys
from unittest.mock import patch

import numpy as np
from peer_rank_paths import LAB, ROOT, read, sha
sys.path.insert(0,str(ROOT))
from qinmeng_worldmodel import scene_memory as sm
import social70_motion as motion

OUT=LAB/"mem70-v1"
HIST=LAB/"suff70-v1/history.npz"
ROSTER=LAB/"gsroad-v1/roster.json"
SOURCE=LAB/"value70-v3/roster.json"
SPLITS=("test","cal")
RADIUS=20.


def lineage(packet,stamps,scene):
    """Observe actual solver calls, never change or replace their decisions."""
    state=None
    chains=[]
    taken=[]
    solve=sm.linear_sum_assignment
    for j,(obs,t,env) in enumerate(zip(packet,stamps,scene,strict=True)):
        current=sm.observation_rows(obs)
        idx=[]
        for row in current:
            hits=np.flatnonzero((obs==row).all(1))
            assert len(hits)==1
            idx.append(int(hits[0]))
        taken.append(idx)
        old=state
        assigned={}
        def record(cost):
            left,right=solve(cost)
            # scene_memory.update uses 1e4 for excluded edges and <1.35 for accepted.
            assert ((cost==1.e4)|(cost<1.35)).all()
            for l,r in zip(left,right,strict=True):
                if cost[l,r]<1.35:
                    assigned[int(r)]=int(l)
            return left,right
        with patch.object(sm,"linear_sum_assignment",record):
            state=sm.update(old,obs,t,env,env[4:6])
        np.testing.assert_array_equal(state.tracks[:len(idx),:10],current)
        nxt=[]
        for q,k in enumerate(idx):
            before=chains[assigned[q]] if q in assigned else ()
            nxt.append((*before,(j,k)))
        if old is not None:
            dt=float(t)-old.time
            # Recover carried slots by matching every propagated state field.
            # Ambiguous identities must fail the audit, never assume a same slot ID.
            old_rows=old.tracks[old.tracks[:,9]>0].copy()
            assert len(old_rows)==len(chains)
            old_rows[:,:2]+=dt*old_rows[:,sm.VX:sm.VY+1]
            old_rows[:,2]*=np.exp(-dt/.6)
            old_rows[:,sm.MISSED]+=dt
            used=set(assigned.values())
            for row in state.tracks[len(idx):]:
                if not row[9]:
                    continue
                sources=[int(k) for k in np.flatnonzero((old_rows==row).all(1)) if k not in used]
                assert len(sources)==1,sources
                used.add(sources[0])
                nxt.append(chains[sources[0]])
        markers=state.tracks[:,9]>0
        np.testing.assert_array_equal(markers,np.arange(sm.CAPACITY)<len(nxt))
        np.testing.assert_array_equal(state.tracks[markers,sm.HITS],[len(p) for p in nxt])
        assert len(set(h for path in nxt for h in path))==sum(map(len,nxt))
        for k,chain in enumerate(nxt):
            last_tick=chain[-1][0]
            assert abs(state.tracks[k,sm.MISSED]-(float(t)-float(stamps[last_tick])))<1.e-6
            assert abs(state.tracks[k,sm.SPAN]-(float(stamps[last_tick])-float(stamps[chain[0][0]])))<1.e-6
        chains=nxt
    return state,chains,taken


def replay():
    obj=OUT/"objects.npz"
    cache=OUT/"cache.npz"
    files=[ROSTER,SOURCE,Path(sm.__file__),Path(motion.__file__),Path(__file__).with_name("mem70_cache.py"),
           Path(__file__).with_name("mem70_objects.py")]
    for f in (obj,cache,HIST):
        meta=f.with_suffix(".json")
        assert sha(f)==read(meta)["data"]
        files.extend([f,meta])
    roster=read(ROSTER)
    assert roster["source"]==sha(SOURCE)
    order=[r["token"] for r in roster["rows"]]
    assert len(order)==1149
    check=read(cache.with_suffix(".json"))
    assert check["source"]==sha(Path(__file__).with_name("mem70_cache.py"))
    assert all(sha(OUT/f)==value for f,value in check["refs"].items() if f.endswith("scene_memory.py"))
    assert read(obj.with_suffix(".json"))["cameras"]==list(motion.CAMS)
    with np.load(obj,allow_pickle=False) as a,np.load(cache,allow_pickle=False) as b,np.load(HIST,allow_pickle=False) as c:
        np.testing.assert_array_equal(a["token"],b["token"])
        np.testing.assert_array_equal(a["token"][:1149],order)
        np.testing.assert_array_equal(c["token"],order)
        obs,times=a["objects"][:1149],a["time"][:1149]
        scene=np.concatenate([c["ego"],c["camera"].reshape(1149,4,-1)],axis=-1)
        tracks=b["tracks"][:1149]
        ema=b["ema"][:1149]
    traces={}
    for i,row in enumerate(roster["rows"]):
        if row["split"] not in SPLITS:
            continue
        state,chains,taken=lineage(obs[i],times[i],scene[i])
        np.testing.assert_array_equal(state.tracks.astype(np.float32),tracks[i])
        np.testing.assert_array_equal((state.ema-scene[i,-1]).astype(np.float32),ema[i])
        traces[row["token"]]=(row,obs[i],times[i],scene[i,:,4:7],state.tracks,chains,taken)
    assert len(traces)==358
    return traces,{p.relative_to(ROOT).as_posix():sha(p) for p in files}


def attach(frame,packet,taken,pose):
    # Rebuild normalized detector boxes from their center and size.
    xy=packet[:,5:7].astype(float)
    half=packet[:,7:9].astype(float)*.5
    d={"box":np.column_stack([xy-half,xy+half]),"cam":packet[:,4].astype(int)}
    ids=np.flatnonzero(packet[:,9]==1.)
    kept=np.asarray(taken,dtype=int)
    def match(selected):
        pairs=motion.matches(frame,d,selected)
        result={int(selected[j]):identity for j,identity in pairs}
        assert len(result)==len(set(result.values()))==len(pairs)
        return result
    raw=match(ids)
    used=match(kept)
    ann=frame["anns"]
    c,s=np.cos(float(pose[2])),np.sin(float(pose[2]))
    rotation=np.array([[c,s],[-s,c]])
    gt={str(t):np.asarray(b[:2],float)@rotation+pose[:2] for t,name,b in
        zip(ann["track_tokens"],ann["gt_names"],ann["gt_boxes"],strict=True) if name=="vehicle"}
    assert all(identity in gt and np.isfinite(gt[identity]).all() for identity in (*raw.values(),*used.values()))
    return raw,used,gt


def observe(trace,frames):
    row,packet,times,poses,tracks,chains,taken=trace
    assert len(frames)==4 and frames[-1]["token"]==row["token"]
    stamps=np.array([int(f["timestamp"]) for f in frames])
    np.testing.assert_array_equal(times,((stamps-stamps[-1])*1.e-6).astype(np.float32))
    assert np.all(np.diff(times)>0.) and times[-1]==0.
    labels=[attach(f,d,k,p) for f,d,k,p in zip(frames,packet,taken,poses,strict=True)]
    rows=[]
    for i,chain in enumerate(chains):
        if len(chain)<2 or chain[-1][0]!=3:
            continue
        a=tracks[i]
        assert a[sm.MISSED]==0 and a[sm.HITS]==len(chain)
        current=np.linalg.norm(a[:2])
        entry=dict(distance=float(current),length=len(chain),recovered=chain[-2][0]!=2,
                   drive=row["drive"],token=row["token"])
        for j,key in enumerate(("raw","kept")):
            ids=[labels[t][j].get(q) for t,q in chain]
            entry[key]=ids
        ids=entry["raw"]
        if ids[-1] is not None:
            gt=labels[3][2][ids[-1]]
            entry["actual_distance"]=float(np.linalg.norm(gt))
            entry["position_error"]=float(np.linalg.norm(a[:2]-gt))
            if ids[-2]==ids[-1]:
                prev=chain[-2][0]
                past=labels[prev][2][ids[-2]]
                velocity=(gt-past)/(float(times[3])-float(times[prev]))
                entry["velocity_error"]=float(np.linalg.norm(a[sm.VX:sm.VY+1]-velocity))
                entry["zero_velocity_error"]=float(np.linalg.norm(velocity))
                entry["speed_error"]=abs(float(np.linalg.norm(a[sm.VX:sm.VY+1])-np.linalg.norm(velocity)))
        rows.append(entry)
    current=tracks[:,9]>0
    return rows,Counter(windows=1,current_measured=len(taken[-1]),linked_current=len(rows),
                        carried=int((current&(tracks[:,sm.MISSED]>0)).sum()),
                        all_slots=int(current.sum()),assigned_over_four_frames=sum(len(y[0]) for y in labels),
                        detections_over_four_frames=int(packet[:,:,9].sum()))


def ratio(a,b):
    return a/b if b else None


def error(rows,key):
    x=[r[key] for r in rows if key in r]
    if not x:
        return dict(n=0)
    return dict(n=len(x),median=float(np.median(x)),mean=float(np.mean(x)),p90=float(np.quantile(x,.9)))


def comparisons(rows,key="raw"):
    identities=[r[key] for r in rows]
    def count(kind):
        if kind=="all":
            pairs=[p for p in identities if None not in p]
        else:
            start=-2 if kind=="last" else 0
            pairs=[(p[start],p[-1]) for p in identities if p[start] is not None and p[-1] is not None]
        same=sum(len(set(p))==1 for p in pairs)
        return dict(covered=len(pairs),coverage=ratio(len(pairs),len(rows)),same=same,
                    switched=len(pairs)-same,agreement=ratio(same,len(pairs)))
    return dict(chains=len(rows),current_labeled=sum(v[-1] is not None for v in identities),
                previous_to_current=count("last"),first_to_current=count("first"),all_measurements=count("all"))


def report(rows):
    return dict(**comparisons(rows),windows=len({r["token"] for r in rows}),
                position_error_m=error(rows,"position_error"),
                velocity_vector_error_mps=error(rows,"velocity_error"),
                speed_abs_error_mps=error(rows,"speed_error"),
                zero_velocity_vector_error_mps=error(rows,"zero_velocity_error"))


def main():
    traces,refs=replay()
    print("reproduced",len(traces),"frozen track and EMA tables",flush=True)
    # Only after the frozen traces and parent links are fixed do we open the annotation logs.
    bylog=defaultdict(list)
    for r in read(SOURCE)["samples"]:
        if r["token"] in traces:
            assert r["split"]==traces[r["token"]][0]["split"]
            bylog[Path(r["file"])].append((r["i"],r["token"]))
    digest=read(HIST.with_suffix(".json"))["refs"]
    entries=defaultdict(list)
    totals=defaultdict(Counter)
    for f,windows in bylog.items():
        key=f.relative_to(ROOT).as_posix()
        assert sha(f)==digest[key]
        refs[key]=digest[key]
        with f.open("rb") as stream:
            frames=pickle.load(stream)
        for i,t in windows:
            assert i>=3
            part=traces[t][0]["split"]
            samples,stats=observe(traces[t],frames[i-3:i+1])
            entries[part].extend(samples)
            totals[part].update(stats)
        del frames
    results={}
    for split,n in zip(SPLITS,(183,175),strict=True):
        rows=entries[split]
        assert totals[split]["windows"]==n and totals[split]["linked_current"]==len(rows)
        stats=read(OUT/"cache.json")["stats"][split]
        assert totals[split]["all_slots"]==stats["slots"] and totals[split]["carried"]==stats["carried"]
        groups={"all":rows,"near":[r for r in rows if r["distance"]<RADIUS],
                "far":[r for r in rows if r["distance"]>=RADIUS],
                "recovered":[r for r in rows if r["recovered"]]}
        results[split]=dict(counts=dict(totals[split]),**{k:report(g) for k,g in groups.items()},
            after_duplicate_suppression=comparisons(rows,"kept"),
            known_true_range={k:comparisons([r for r in rows if "actual_distance" in r and
                (r["actual_distance"]<RADIUS)==near]) for k,near in (("near",True),("far",False))},
            drives={drive:comparisons([r for r in rows if r["drive"]==drive]) for drive in sorted({r["drive"] for r in rows})})
        print(split,results[split]["counts"],flush=True)
        for k in groups:
            x=results[split][k]
            print(k,x["chains"],x["first_to_current"],x["previous_to_current"],flush=True)
    assert all(sha(ROOT/k)==v for k,v in refs.items())
    output=dict(source=sha(Path(__file__)),refs=refs,results=results,
        protocol=dict(replay="Record the original Hungarian decisions and verify every propagated missing track. Reproduce terminal tracks and EMA exactly before reading annotations.",
            scope="Only histories ending at the current measurement, with at least 2 measured detections. Carried terminal tracks excluded. Windows may overlap.",
            identity="Per frame social70_motion.matches, projected vehicle box IoU >= 0.25, Hungarian one-to-one over all masked detections. Secondary audit uses only deduplicated detections.",
            endpoints="First or latest previous measured detection versus current. Coverage denominator is all eligible measured chains. All-measurement check requires every measured point to have a label.",
            range="Estimated current center below 20 m vs at least 20 m. Supplemental true distances condition on current GT match.",
            errors="Current center error for labeled endpoints. Velocity errors use only matching latest two IDs, their observed timestamp separation and odometry-aligned GT displacement. Includes a zero-velocity comparison.",
            limits="Projected matches are proxies. Uncovered chains have unknown identity. These are chain-level disagreements, not unique-object recall or the benchmark ID-switch metric. No future observations. No policy or model changes."))
    path=OUT/"identity.json"
    payload=(json.dumps(output,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==payload
    else:
        with path.open("xb") as fp:
            fp.write(payload)


if __name__=="__main__":
    main()
