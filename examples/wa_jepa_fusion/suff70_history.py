"""CPU-only backfill probe. Four historical observations per token, no targets or proposals."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OPENBLAS_NUM_THREADS"]="1"
from collections import defaultdict
import hashlib
import json
from pathlib import Path,PurePosixPath
import pickle

import numpy as np
from peer_rank_paths import LAB,ROOT,read
import value70_history as history

GS=LAB/"gsroad-v1"
PCA=LAB/"encoder70-v1/context.npz"
COHORT=LAB/"raw-signal-census-v1/cohort.json"
OUT=LAB/"suff70-v1"
DATA=OUT/"history.npz"
META=OUT/"history.json"
VIEWS=("CAM_L0","CAM_F0","CAM_R0","CAM_B0","CAM_L1","CAM_R1","CAM_L2","CAM_R2")
EGO=("vx_m_s","vy_m_s","ax_m_s2","ay_m_s2","x_m","y_m","yaw_rad")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def reference(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def load_banks(tokens,refs):
    meta=read(PCA.with_suffix(".json"))
    assert sha(PCA)==meta["meta"]
    with np.load(PCA,allow_pickle=False) as p:
        fit=p["token"][p["fit_index"]]
        fit_allowed={r["token"] for r in read(GS/"roster.json")["rows"] if r["split"]=="fit"}
        assert len(fit)>0 and set(fit)<=fit_allowed
    windows=[]
    indices=[]
    for side,(src,features,extractor) in enumerate((("inputs","features","gsroad_features"),
                                                     ("extra","features8","gsroad_eight"))):
        cfg=GS/(src+".json")
        idx=cfg.with_suffix(".npz")
        m=read(cfg)
        assert m["data"]==sha(idx) and m["roster"]==sha(GS/"roster.json")
        assert tuple(m["views"])==VIEWS[side*4:side*4+4]
        assert m["source"]==sha(Path(__file__).with_name("gsroad_"+src+".py"))
        if side:
            assert m["inputs"]==sha(GS/"inputs.json")
            for path in (COHORT,Path(history.__file__)):
                assert m["refs"][reference(path)]==sha(path)
        else:
            assert m["dino"]==sha(PCA.with_suffix(".json"))
        with np.load(idx,allow_pickle=False) as p:
            np.testing.assert_array_equal(p["token"],tokens)
            ids=p["indices"].reshape(len(tokens),4,4)
            if side:
                np.testing.assert_array_equal(p["times"],times)
                np.testing.assert_allclose(p["poses"],poses,atol=1.e-10,rtol=0.)
                history_tokens=p["history"]
                image_paths=p["paths"]
            else:
                times,poses=p["times"],p["poses"]
        f=read(GS/(features+".json"))
        bank=Path(f["features"])
        assert f["inputs"]==sha(cfg) and f["source"]==sha(Path(__file__).with_name(extractor+".py"))
        assert f["pca"]==meta["meta"] and f["base"]==meta["checkpoint"] and f["channels"]==24
        assert f["count"]==m["images"]==7060 and f["digest"]==sha(bank)
        refs[reference(bank)]=f["digest"]
        patches=np.load(bank,mmap_mode="r",allow_pickle=False)
        assert patches.shape==(7060,24,16,32) and patches.dtype==np.float16
        np.testing.assert_array_equal(np.unique(ids),np.arange(len(patches)))
        pooled=np.empty((len(patches),24),np.float32)
        for j in range(0,len(patches),128):
            span=slice(j,j+128)
            pooled[span]=patches[span].mean(axis=(-2,-1),dtype=np.float32)
        gathered=pooled[ids]
        check=patches[ids[::31]].astype(np.float64).mean(axis=(-2,-1))
        np.testing.assert_allclose(gathered[::31],check,atol=2.e-6,rtol=0.)
        windows.append(gathered)
        indices.append(ids)
    np.testing.assert_array_equal(indices[0],indices[1])
    np.testing.assert_array_equal(history_tokens[:,-1],tokens)
    assert (np.diff(times,axis=1)>0).all() and (times[:,-1]==0).all()
    return np.concatenate(windows,axis=2),indices,history_tokens,image_paths,poses,times,len(fit)


def motions(tokens,indices,histories,paths,poses,times,refs):
    logs=read(COHORT)["logs"]
    by_file=defaultdict(dict)
    for n,t in enumerate(tokens):
        path=PurePosixPath(paths[indices[1][n,3,0]])
        log=path.parts[0]
        assert path.parts[1]==VIEWS[4] and len(path.parts)==3
        by_file[log][t]=n
    ego=np.empty((len(tokens),4,len(EGO)),np.float32)
    seen=set()
    mapping=[{},{}]
    max_pose_error=0.
    for log,requested in by_file.items():
        source=Path(logs[log]["file"])
        assert source.stem==log and sha(source)==logs[log]["sha"]
        refs[reference(source)]=logs[log]["sha"]
        # The source pickle stores a full drive. Inspect only the token for
        # locating each cutoff. The extractor receives the four-frame slice.
        with source.open("rb") as stream:
            frames=pickle.load(stream)
        remaining=set(requested)
        for i,current in enumerate(frames):
            t=current["token"]
            if t not in remaining:
                continue
            assert i>=3 and t not in seen
            n=requested[t]
            hist=frames[i-3:i+1]
            assert [f["token"] for f in hist]==histories[n].tolist()
            stamps=np.asarray([int(f["timestamp"]) for f in hist],np.int64)
            np.testing.assert_array_equal(times[n],(stamps-stamps[-1])*1.e-6)
            # No navigation command is needed by this probe.
            packet=[dict(ego2global_rotation=f["ego2global_rotation"],
                         ego2global_translation=f["ego2global_translation"],
                         ego_dynamic_state=f["ego_dynamic_state"],driving_command=None) for f in hist]
            world,dynamics,_=history.original_arrays(packet,3)
            local=history.local_poses(world)
            err=float(np.max(np.abs(local-poses[n])))
            assert err<1.e-9,(t,err)
            max_pose_error=max(max_pose_error,err)
            ego[n]=np.column_stack((np.asarray(dynamics,float),local))
            for j,f in enumerate(hist):
                for a,name in enumerate(VIEWS):
                    side=a//4
                    cam=f["cams"][name]["data_path"]
                    assert PurePosixPath(cam).parts[:2]==(log,name)
                    index=int(indices[side][n,j,a%4])
                    if side:
                        assert cam==paths[index]
                    assert mapping[side].setdefault(cam,index)==index
            seen.add(t)
            remaining.remove(t)
            if not remaining:
                break
        del frames
        assert not remaining
    assert seen==set(tokens)
    for group in mapping:
        assert len(group)==len(set(group.values()))==7060
    assert (ego[:,-1,4:]==0).all()
    return ego,max_pose_error,len(by_file)


def main():
    files=[GS/"roster.json",PCA,PCA.with_suffix(".json"),COHORT,Path(history.__file__),
           *(GS/name for name in ("inputs.json","inputs.npz","extra.json","extra.npz",
                                  "features.json","features8.json")),
           *(Path(__file__).with_name("gsroad_"+k+".py") for k in ("inputs","extra","features","eight"))]
    refs={reference(f):sha(f) for f in files}
    tokens=np.asarray([r["token"] for r in read(GS/"roster.json")["rows"]])
    assert len(tokens)==len(set(tokens))==1149
    camera,ids,histories,paths,poses,times,nfit=load_banks(tokens,refs)
    ego,max_error,nlogs=motions(tokens,ids,histories,paths,poses,times,refs)
    assert camera.shape==(1149,4,8,24) and ego.shape==(1149,4,7)
    assert np.isfinite(camera).all() and np.isfinite(ego).all()
    assert all(sha(ROOT/f)==v for f,v in refs.items())
    OUT.mkdir(exist_ok=True)
    arrays=dict(token=tokens,camera=camera,ego=ego)
    if not DATA.exists():
        with DATA.open("xb") as stream:
            np.savez_compressed(stream,**arrays)
    with np.load(DATA,allow_pickle=False) as p:
        assert p.files==list(arrays)
        for key,val in arrays.items():
            np.testing.assert_array_equal(p[key],val)
            assert p[key].dtype==val.dtype
    report=dict(data=sha(DATA),source=sha(Path(__file__)),refs=refs,windows=len(tokens),
                shape={k:list(v.shape) for k,v in arrays.items()},views=VIEWS,ego_fields=EGO,
                dtype="camera and ego float32, token Unicode",
                order="gsroad-v1/roster.json. Four observations from oldest to current inclusive.",
                camera="DINO PCA channels averaged over the 16 x 32 patch grid independently per frame and view.",
                ego="Velocity and acceleration in each observed body frame. Rear-axle x, y and wrapped yaw relative to current. No commands.",
                cutoff="Only raw observations [i-3:i+1] enter the feature extractor. No proposals, labels, map, or future frames.",
                time_min_s=times.min(0).tolist(),time_max_s=times.max(0).tolist(),
                pose_max_error=max_error,logs=nlogs,pca_fit_windows=nfit,
                refs_base="Repository root, or absolute path for external read-only feature banks.")
    payload=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if META.exists():
        assert META.read_bytes()==payload
    else:
        with META.open("xb") as stream:
            stream.write(payload)
    print("verified",report["shape"],max_error,nlogs,nfit,report["data"],flush=True)


if __name__=="__main__":
    main()
