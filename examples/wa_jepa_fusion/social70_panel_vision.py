"""Extract a new camera panel with frozen WA/SSD, independent of truth and scoring."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import inspect
import time

import social70_detect as det
import navhard_score as ns
from social70_detect import hc, torch, cv2, np, sha, read, save, write, CAMS

PANEL=ns.ROOT/"refine-logs/wa-jepa-qinmeng/navhard-recovery/cross-thread-v6/panel.json"
OUT=det.OUT/"panel"
CONTROL="REPLACE_WITH_LOCAL_CONTROL_ID"


def roster():
    panel=read(PANEL)
    stages,groups=ns.split()
    rows={}
    drives={}
    assert len(panel["selected"])==12 and panel["windows"]==294
    for group in panel["selected"]:
        roots=tuple(group["roots"])
        flat=list(roots)+[t for pair in groups[roots] for t in pair]
        assert len(flat)==group["windows"]
        for j,t in enumerate(flat):
            stage=int(j>=2)
            assert t in stages[stage] and t not in rows
            rows[t]=dict(panel="hard",stage=stage)
            drives[t]=group["drive"]
    assert len(rows)==294 and len(set(drives.values()))==12 and CONTROL not in rows
    assert CONTROL in stages[0]
    return rows,drives


def inputs(rows,drives):
    # The control is present for verification only and is excluded from both returned files.
    images=hc.bind([],{CONTROL:dict(panel="hard",stage=0),**rows})
    source=inspect.getclosurevars(images).nonlocals["info"]
    assert list(source)==[CONTROL,*rows]
    paths={}
    packets=[]
    frame_ids=set()
    for t,(file,i) in source.items():
        synthetic=i is None
        if synthetic:
            with file.open("rb") as f:
                raw=hc.SceneReader(f).load()
            m=raw["scene_metadata"]
            assert m["num_history_frames"]==4 and m["initial_token"]==t
            log=m["log_name"]
            hist=raw["frames"][:4]
        else:
            assert i>=3
            log=file.stem
            hist=hc.seq(file)[i-3:i+1]
        assert t==CONTROL or log.startswith(drives[t]+"_")
        assert len(hist)==4 and hist[-1]["token"]==t
        times=np.array([int(f["timestamp"]) for f in hist],np.int64)
        assert np.all(np.diff(times)>0)
        poses=det.local_poses(np.stack([det.pose(f,synthetic) for f in hist]).astype(float))
        frames=[]
        for f in hist:
            if t!=CONTROL:
                frame_ids.add(f["token"])
            views=[]
            for cam in CAMS:
                if synthetic:
                    v=f["camera_dict"][cam.lower()]
                    path=hc.LOCAL/"data/synthetic-sensors"/v["data_path"]
                else:
                    v=f["cams"][cam]
                    path=hc.resolve(v["data_path"])
                if not path.is_file():
                    raise FileNotFoundError(path)
                idx=paths.setdefault(path,len(paths))
                views.append((idx,v["cam_intrinsic"],v["sensor2lidar_rotation"],v["sensor2lidar_translation"]))
            frames.append(views)
        packets.append((t,(times-times[-1])*1.e-6,poses,frames))
    assert min(v[0] for p in packets[1:] for frame in p[3] for v in frame)==16
    return images,list(paths),packets,frame_ids


def wa(rows,images,old):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    net,info=hc.native.load_model()
    assert info["checkpoint_sha256"]==hc.WEIGHTS and tuple(hc.native.CAMS)==CAMS
    tokens=list(rows)
    control=hc.pool(net,[images(CONTROL),images(CONTROL)])[0]
    err=float(abs(control-old).max())
    assert err<.0001,err
    print("WA control",err,flush=True)
    batches=[]
    clock=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        jobs={}
        for i in range(0,len(tokens),2):
            for k in range(i,min(i+12,len(tokens))):
                if k not in jobs:
                    jobs[k]=pool.submit(images,tokens[k])
            batches.append(hc.pool(net,[jobs.pop(k).result() for k in (i,i+1)]))
            if (i+2)%100==0 or (i+2)==len(tokens):
                print("WA windows",i+2,round(time.monotonic()-clock,2),flush=True)
    x=np.concatenate(batches)
    assert x.shape==(294,4,2,512) and np.isfinite(x).all()
    del net
    torch.cuda.empty_cache()
    return x,err,info


def detect(paths,packets,previous):
    # Redirect only this process's intermediate SSD cache into a fresh temporary directory.
    with TemporaryDirectory(dir=OUT,prefix="vision_") as folder:
        with patch.object(det,"OUT",Path(folder)):
            det.detect(paths)
            det.aggregate(paths,packets,True)
            with np.load(Path(folder)/"detect.npz",allow_pickle=False) as z:
                obs=dict(z)
    assert obs["token"][0]==CONTROL and obs.keys()==previous.keys()
    i=previous["token"].tolist().index(CONTROL)
    start,end=previous["offsets"][i,[0,4]]
    cut=int(obs["offsets"][0,-1])
    assert cut==end-start>0
    assert np.array_equal(obs["offsets"][0],previous["offsets"][i]-start)
    errors={}
    for k in obs:
        if k=="offsets":
            obs[k]=obs[k][1:]-cut
            continue
        if k in ("token","times","poses"):
            new,old=obs[k][0],previous[k][i]
            obs[k]=obs[k][1:]
        else:
            new,old=obs[k][:cut],previous[k][start:end]
            obs[k]=obs[k][cut:]
        if np.asarray(new).dtype.kind=="f":
            errors[k]=float(np.max(np.abs(new-old)))
            assert errors[k]<1.e-4,(k,errors[k])
        else:
            assert np.array_equal(new,old),k
    assert len(obs["token"])==294 and obs["offsets"][0,0]==0
    assert obs["offsets"][-1,-1]==len(obs["xy"]) and np.isfinite(obs["xy"]).all()
    print("SSD control",cut,errors,flush=True)
    return obs,dict(detections=cut,max_errors=errors)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,drives=roster()
    images,paths,packets,history=inputs(rows,drives)
    prior=read(det.OUT/"detect.json")
    baseline=read(hc.OUT/"context.json")
    assert sha(hc.OUT/"context.npz")==baseline["data"]
    assert sha(det.OUT/"detect.npz")==prior["data"]
    assert sha(Path(det.__file__))==prior["code"] and sha(Path(hc.__file__))==baseline["source"]["code"]
    assert sha(det.OUT/"detect-images.npz")==prior["cache"]
    with np.load(det.OUT/"detect.npz",allow_pickle=False) as z:
        previous=dict(z)
    with np.load(hc.OUT/"context.npz",allow_pickle=False) as z:
        assert np.array_equal(z["token"],previous["token"])
        old=z["x"][z["token"].tolist().index(CONTROL)]
        previous_tokens=set(z["token"])
    with np.load(det.OUT/"detect-images.npz",allow_pickle=False) as z:
        previous_paths=set(z["path"])
    assert not set(rows)&previous_tokens and not history&previous_tokens
    assert not set(map(str,paths[16:]))&previous_paths
    assert set(map(str,paths[:16]))<=previous_paths
    print("panel",len(rows),"unique images",len(paths)-16,flush=True)
    x,diff,model=wa(rows,images,old)
    obs,control=detect(paths,packets,previous)
    assert list(rows)==obs["token"].tolist()
    with ThreadPoolExecutor(6) as pool:
        digest=hashlib.sha256(b"".join(pool.map(det.hash_frame,paths[16:]))).hexdigest()
    write(OUT/"context.npz",token=obs["token"],x=x)
    write(OUT/"detect.npz",**obs)
    meta=dict(panel=sha(PANEL),code=sha(Path(__file__)),context=sha(OUT/"context.npz"),
              detect=sha(OUT/"detect.npz"),windows=len(rows),groups=12,images=len(paths)-16,
              input_digest=digest,token_digest=hc.checksum(list(rows)),projected=len(obs["xy"]),
              current_nonempty=int((obs["offsets"][:,4]>obs["offsets"][:,3]).sum()),
              cameras=CAMS,wa=model,ssd=det.SSD_SHA,threshold=det.MIN,
              control=dict(token=CONTROL,wa_max_error=diff,ssd=control),
              source=dict(wa=sha(Path(hc.__file__)),ssd=sha(Path(det.__file__)),
                          split=sha(ns.SPLITS/"navhard_two_stage.yaml"),context=baseline["data"],
                          detect=prior["data"],mapping=sha(Path(ns.__file__))),
              isolation=dict(previous_windows=len(previous_tokens),token_overlap=0,
                             history_vs_previous_window_overlap=0,image_path_overlap=0,
                             previous_peer_training_groups=sum(bool(g["peer_training"]) for g in read(PANEL)["selected"]),
                             control_removed=True,history_frames=4))
    save(OUT/"vision.json",meta)
    print("sealed",meta["context"],meta["detect"],flush=True)


if __name__=="__main__":
    main()
