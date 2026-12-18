"""Frozen sensor-only observations, frame-local nearest detections, no track or future matching."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import json
import sys
import numpy as np

from peer_rank_paths import LAB, ROOT, read, sha
sys.path.insert(0,str(ROOT))
from qinmeng_worldmodel import social_rollout as sr

OUT=LAB/"mem70-v1"
DATA=OUT/"objects.npz"
META=OUT/"objects.json"
SOC=LAB/"social70-v2"
ORDER=LAB/"roadfix-v1/inputs.npz"
CAMS=("CAM_L0","CAM_F0","CAM_R0","CAM_B0")
FIELDS=("x_m","y_m","score","coco_class","camera_id","u_center","v_center","width","height","mask")
KEYS=("token","times","poses","offsets","xy","edge","box","score","kind","cam")
SLOTS=16
RANGE_M=65.
MIN_SCORE=.20


def provenance():
    main=read(SOC/"detect.json")
    panel=read(SOC/"panel/vision.json")
    detect=Path(__file__).with_name("social70_detect.py")
    vision=Path(__file__).with_name("social70_panel_vision.py")
    pose=Path(__file__).with_name("value70_history.py")
    assert sha(SOC/"detect.npz")==main["data"]==panel["source"]["detect"]
    assert sha(SOC/"panel/detect.npz")==panel["detect"]
    assert sha(detect)==main["code"]==panel["source"]["ssd"]
    assert sha(vision)==panel["code"] and sha(pose)==main["source"]["pose"]
    assert main["weight"]==panel["ssd"] and main["min_score"]==panel["threshold"]==MIN_SCORE
    assert main["cameras"]==panel["cameras"]==list(CAMS) and main["range_m"]==RANGE_M
    assert sorted(map(int,main["classes"]))==list(sr.KINDS)==[3,4,6,8]
    assert panel["isolation"]["control_removed"] and panel["isolation"]["history_frames"]==4
    assert max(panel["control"]["ssd"]["max_errors"].values())<1.e-4
    assert sha(ORDER)==read(ORDER.with_suffix(".json"))["data"]
    files=[ORDER,ORDER.with_suffix(".json"),SOC/"detect.npz",SOC/"detect.json",
           SOC/"panel/detect.npz",SOC/"panel/vision.json",detect,vision,pose,Path(sr.__file__)]
    return main,panel,{f.relative_to(ROOT).as_posix():sha(f) for f in files}


def encode(path,meta):
    with np.load(path,allow_pickle=False) as z:
        d={k:z[k] for k in KEYS}
    token,times,poses,offsets=[d[k] for k in KEYS[:4]]
    n,m=len(token),len(d["score"])
    assert n==meta["windows"] and m==meta["projected"]
    assert times.shape==(n,4) and poses.shape==(n,4,3) and offsets.shape==(n,5)
    assert np.isfinite(times).all() and np.isfinite(poses).all()
    assert (times[:,-1]==0).all() and (np.diff(times,axis=1)>0).all() and (poses[:,-1]==0).all()
    assert offsets[0,0]==0 and offsets[-1,-1]==m and (np.diff(offsets,axis=1)>=0).all()
    np.testing.assert_array_equal(offsets[1:,0],offsets[:-1,-1])
    assert d["xy"].shape==(m,2) and d["box"].shape==(m,4)
    assert d["edge"].dtype==np.bool_ and all(d[k].shape==(m,) for k in ("edge","cam","score","kind"))
    # social70_detect.project already transforms ground intersections into the latest
    # rear axle frame using each exposure's extrinsics and odometry. Do not warp twice.
    pos=sr.centers(d)
    origins=np.repeat(poses[:,:,:2].reshape(-1,2),np.diff(offsets,axis=1).ravel(),axis=0)
    dist=np.linalg.norm(pos-origins,axis=1)
    # Cross-check the response of the center correction to odometry and edge flags.
    foot=np.linalg.norm(d["xy"]-origins,axis=1)
    shift=np.where(d["edge"],0.,np.where(d["kind"]==4,.6,np.where(d["kind"]>=6,2.,1.45)))
    np.testing.assert_allclose(dist,foot+shift*foot/np.maximum(.1,foot),atol=1.e-10,rtol=0.)
    b=d["box"].astype(float)
    size=b[:,2:]-b[:,:2]
    uv=.5*(b[:,:2]+b[:,2:])
    score,kind,cam=d["score"],d["kind"],d["cam"]
    ok=(np.isfinite(dist)&(dist>0.)&(dist<=RANGE_M)&np.isfinite(b).all(1)&
        (b>=0.).all(1)&(b<=1.).all(1)&(size>0.).all(1)&(score>=MIN_SCORE)&(score<=1.)&
        np.isin(kind,sr.KINDS)&np.isin(cam,np.arange(len(CAMS))))
    values=np.column_stack((pos,score,kind,cam,uv,size,np.ones(m))).astype(np.float32)
    objects=np.zeros((n,4,SLOTS,len(FIELDS)),np.float32)
    counts=np.zeros((n,4),int)
    kept_edges=0
    for i,limits in enumerate(offsets):
        for j,(a,bound) in enumerate(zip(limits[:-1],limits[1:],strict=True)):
            candidates=np.flatnonzero(ok[a:bound])+a
            counts[i,j]=len(candidates)
            if not len(candidates):
                continue
            order=np.lexsort((candidates,-score[candidates],dist[candidates]))
            selected=candidates[order[:SLOTS]]
            kept_edges+=int(d["edge"][selected].sum())
            objects[i,j,:len(selected)]=values[selected]
            # Selection is independent across exposures, even when the ego has moved.
            np.testing.assert_allclose(dist[selected],np.sort(dist[candidates])[:SLOTS],atol=0.,rtol=0.)
    mask=objects[:,:,:,9]==1
    np.testing.assert_array_equal(mask.sum(2),np.minimum(counts,SLOTS))
    np.testing.assert_array_equal(mask,np.arange(SLOTS)<mask.sum(2,keepdims=True))
    assert not objects[~mask].any() and np.isfinite(objects).all()
    check_dist=np.linalg.norm(objects[...,:2]-poses[:,:,None,:2],axis=-1)
    assert (check_dist[mask]<=RANGE_M+1.e-5).all()
    assert (np.diff(check_dist,axis=2)[mask[:,:,1:]]>=-1.e-5).all()
    stats=dict(windows=n,projected=m,valid=int(ok.sum()),out_of_range=int((dist>RANGE_M).sum()),
               filtered=int((~ok).sum()),retained=int(mask.sum()),retained_flagged_edge=kept_edges,
               truncated=int((counts-SLOTS).clip(min=0).sum()),frames_truncated=int((counts>SLOTS).sum()),
               max_before_cap=int(counts.max()))
    assert stats["retained"]+stats["truncated"]+stats["filtered"]==m
    return token,times.astype(np.float32),objects,stats


def coverage(observations):
    seen=observations[...,9]==1
    counts=seen.sum(2)
    return dict(windows=len(counts),frames=counts.size,retained=int(counts.sum()),
                nonempty_by_frame=(counts>0).sum(0).tolist(),empty_frames=int((counts==0).sum()),
                empty_windows=int((counts.sum(1)==0).sum()),current_nonempty=int((counts[:,-1]>0).sum()),
                all_four_nonempty=int((counts.min(1)>0).sum()),mean_per_frame=float(counts.mean()),
                classes={str(k):int((observations[...,3]==k).sum()) for k in sr.KINDS},
                cameras={name:int(((observations[...,4]==k)&seen).sum()) for k,name in enumerate(CAMS)})


def main():
    main_meta,panel_meta,refs=provenance()
    with np.load(ORDER,allow_pickle=False) as z:
        wanted=z["token"]
    first=encode(SOC/"detect.npz",main_meta)
    second=encode(SOC/"panel/detect.npz",panel_meta)
    source,times,observations=(np.concatenate([first[k],second[k]]) for k in range(3))
    index={t:i for i,t in enumerate(source)}
    assert len(index)==len(source)==len(wanted)==len(set(wanted))==2151
    ids=np.asarray([index[t] for t in wanted])
    np.testing.assert_array_equal(source[ids],wanted)
    objects=observations[ids]
    time=times[ids]
    assert objects.shape==(2151,4,16,10) and time.shape==(2151,4)
    assert np.all(time[:,-1]==0.) and np.all(np.diff(time,axis=1)>0.)
    output=dict(token=wanted,objects=objects,time=time)
    assert all(sha(ROOT/f)==digest for f,digest in refs.items())
    OUT.mkdir(exist_ok=True)
    if not DATA.exists():
        with DATA.open("xb") as file:
            np.savez_compressed(file,**output)
    with np.load(DATA,allow_pickle=False) as z:
        assert set(z.files)==set(output)
        for k,v in output.items():
            assert z[k].dtype==v.dtype
            np.testing.assert_array_equal(z[k],v)
    stats=coverage(objects)
    details=dict(source=sha(Path(__file__)),data=sha(DATA),refs=refs,windows=len(wanted),
                 fields=FIELDS,shape=list(objects.shape),time_shape=list(time.shape),
                 dtype="objects and time float32, token Unicode",cameras=CAMS,classes=main_meta["classes"],
                 weight=main_meta["weight"],min_score=MIN_SCORE,max_distance_m=RANGE_M,
                 order="roadfix-v1/inputs.npz token order only. Oldest to current. Each frame sorted by distance from its exposure rear axle, then descending score and source index.",
                 coordinates="Metres in current rear-axle frame, x forward, y left. Cached bottom midpoint projected on ground and odometry compensated. social_rollout.centers estimates centers.",
                 time="Exposure seconds relative to latest observation, latest=0.",
                 box="u,v,width,height normalized within the corresponding camera. Camera indices 0..3. Missing slots zero in all fields.",
                 scope="Four history frames, four primary cameras. No future, labels, candidate features or identity matching.",
                 limitations="Flat ground and class-size assumptions. Uncertain edge, occluded or scale-inconsistent boxes retain ground contact instead of center offset. Multiple views can duplicate a vehicle. Slot ranks are not persistent identities. Coverage is observation count, not recall.",
                 coverage=stats,sources=dict(main=first[3],panel=second[3]),
                 time_min_s=time.min(0).tolist(),time_max_s=time.max(0).tolist(),
                 source_reordered=bool((ids!=np.arange(len(ids))).any()))
    payload=(json.dumps(details,indent=2,allow_nan=False)+"\n").encode()
    if META.exists():
        assert META.read_bytes()==payload
    else:
        with META.open("xb") as f:
            f.write(payload)
    print("verified",details["data"],details["sources"],stats,flush=True)


if __name__=="__main__":
    main()
