"""Stream four additional historical views, preserving the registered four-frame order."""
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from gsroad_inputs import OUT, V3, STORE, LAB, H, W, read, sha, digest, hc, np, pv, threadpool_limits

VIEWS=("CAM_L1","CAM_R1","CAM_L2","CAM_R2")
RAW=LAB/"raw-signal-census-v1/cohort.json"
SHARDS=(142,144,146,148)
RGB=STORE/"extra_rgb.npy"
META=OUT/"extra.json"
FILE=OUT/"extra.npz"


class HashReader:
    """Compute the compressed archive digest during the single sequential pass."""
    def __init__(self,source):
        self.source=source
        self.hash=hashlib.sha256()

    def read(self,n=-1):
        chunk=self.source.read(n)
        self.hash.update(chunk)
        return chunk


def bindings():
    roster=read(OUT/"roster.json")
    records=read(V3/"roster.json")
    raw=read(RAW)
    inputs=read(OUT/"inputs.json")
    assert roster["source"]==sha(V3/"roster.json") and records["cohort"]==sha(RAW)
    assert inputs["roster"]==sha(OUT/"roster.json") and inputs["data"]==sha(OUT/"inputs.npz")
    assert inputs["source"]==sha(Path(__file__).with_name("gsroad_inputs.py"))
    with np.load(OUT/"inputs.npz",allow_pickle=False) as z:
        tokens,poses,times,orig,original_idx=(z[k] for k in ("token","poses","times","projection","indices"))
    assert len(tokens)==len(set(tokens))==1149
    assert tokens.tolist()==[r["token"] for r in records["samples"]]==[r["token"] for r in roster["rows"]]
    assert (times[:,-1]==0).all() and (np.diff(times,axis=1)>0).all()
    checked=set()
    paths={}
    indices=np.full((len(tokens),16),-1,dtype=np.int64)
    matrices=np.empty((len(tokens),16,3,4),dtype=np.float64)
    shard_paths={k:{} for k in SHARDS}
    ray_error=0.
    history=[]
    for n,item in enumerate(records["samples"]):
        src=Path(item["file"])
        log=item["log"]
        entry=raw["logs"][log]
        if src not in checked:
            assert src.stem==log and digest(src)==entry["sha"]
            checked.add(src)
        frame=item["i"]
        assert frame>=3
        hist=hc.seq(src)[frame-3:frame+1]
        assert len(hist)==4 and hist[-1]["token"]==tokens[n]
        history.append([h["token"] for h in hist])
        relative=pv.det.local_poses(np.stack([pv.det.pose(h,False) for h in hist]))
        np.testing.assert_allclose(poses[n],relative,atol=1.e-10,rtol=0)
        np.testing.assert_array_equal(times[n],[(int(h["timestamp"])-int(hist[-1]["timestamp"]))*1.e-6 for h in hist])
        for j,h in enumerate(hist):
            x,y,yaw=relative[j]
            c,s=np.cos(yaw),np.sin(yaw)
            R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            pos=np.array([x,y,0.])
            for a,name in enumerate((*VIEWS,*inputs["views"])):
                cam=h["cams"][name]
                key=cam["data_path"]
                path=PurePosixPath(key)
                assert path.parts[:2]==(log,name) and len(path.parts)==3 and path.suffix==".jpg"
                K=np.asarray(cam["cam_intrinsic"],float)
                rot=np.asarray(cam["sensor2lidar_rotation"],float)
                tr=np.asarray(cam["sensor2lidar_translation"],float)
                M=K@np.linalg.inv(R@rot)
                projection=np.column_stack([M,-M@(R@tr+pos)])
                if a>=4:
                    if abs(projection-orig[n,4*j+a-4]).max()>1.e-8:
                        raise ValueError("Frozen camera reprojection mismatch")
                    continue
                idx=paths.setdefault(key,len(paths))
                indices[n,4*j+a]=idx
                matrices[n,4*j+a]=projection
                shard_paths[entry["shard"]][key]=idx
                # Construct 3D points by independent backprojection in the camera frame.
                if j==3 or n%37==0:
                    pix=np.array([[0.,0.,1.],[960.,540.,1.],[1919.,1079.,1.]])
                    camera=np.linalg.solve(K,pix.T)*np.array([3.,10.,17.])
                    world=R@(rot@camera+tr[:,None])+pos[:,None]
                    test=projection[:,:3]@world+projection[:,3:]
                    ray_error=max(ray_error,float(np.abs(test/test[2:]-pix.T).max()))
    assert ray_error<1.e-7 and np.isfinite(matrices).all()
    assert len(paths)==sum(map(len,shard_paths.values()))==7060
    np.testing.assert_array_equal(indices,original_idx)
    np.testing.assert_array_equal(np.unique(indices),np.arange(len(paths)))
    return dict(token=tokens,indices=indices,projection=matrices,times=times,poses=poses,
                history=np.asarray(history),paths=np.asarray(list(paths))),shard_paths,raw["archive_hashes"],ray_error


def decode(blob,dest,index,check):
    cv=hc.cv2
    bgr=cv.imdecode(np.frombuffer(blob,np.uint8),cv.IMREAD_COLOR)
    assert bgr.shape==(1080,1920,3)
    rgb=cv.resize(bgr,(W,H),interpolation=cv.INTER_AREA)[...,::-1]
    error=None
    if check:
        with hc.Image.open(io.BytesIO(blob)) as image:
            other=np.asarray(image.convert("RGB"))
        control=cv.resize(other,(W,H),interpolation=cv.INTER_AREA)
        error=int(np.abs(control.astype(np.int16)-rgb).max())
        if error>3:
            raise ValueError(("RGB decoders disagree",index,error))
    dest[index]=rgb
    return index,hashlib.sha256(blob).digest(),hashlib.sha256(rgb.tobytes()).digest(),error


def scan(shard,required,expected,images,workers):
    path=LAB/"archives"/f"openscene_sensor_trainval_camera_{shard}.tgz"
    tic=time.monotonic()
    pending=deque()
    found=set()
    controls=set()
    results=[]
    assert required
    with path.open("rb",buffering=1024*1024) as src:
        hashed=HashReader(src)
        with gzip.GzipFile(fileobj=hashed,mode="rb") as zipped:
            with tarfile.open(fileobj=zipped,mode="r|",bufsize=256*1024) as tar:
                for entry in tar:
                    if not entry.isfile():
                        continue
                    parts=PurePosixPath(entry.name).parts
                    if len(parts)!=6 or parts[:3]!=("openscene-v1.1","sensor_blobs","trainval"):
                        continue
                    key="/".join(parts[3:])
                    if key not in required:
                        continue
                    assert key not in found and 0<entry.size<32*1024*1024
                    found.add(key)
                    payload=tar.extractfile(entry).read()
                    assert len(payload)==entry.size
                    test=parts[-2] not in controls
                    controls.add(parts[-2])
                    pending.append(workers.submit(decode,payload,images,required[key],test))
                    if len(pending)>=8:
                        results.append(pending.popleft().result())
            while zipped.read(1024*1024):
                pass
        while hashed.read(1024*1024):
            pass
        assert hashed.hash.hexdigest()==expected,shard
    assert found==required.keys() and controls==set(VIEWS),shard
    results.extend(q.result() for q in pending)
    print("shard",shard,"images",len(results),"s",round(time.monotonic()-tic,2),flush=True)
    return results


def main():
    started=time.monotonic()
    if META.exists() or FILE.exists() or RGB.exists():
        raise FileExistsError("Preserve existing extra-view outputs")
    hc.cv2.setNumThreads(1)
    data,requests,archives,error=bindings()
    n=len(data["paths"])
    print("bound",len(data["token"]),n,{k:len(v) for k,v in requests.items()},"ray_error_px",error,flush=True)
    images=np.lib.format.open_memmap(RGB,mode="w+",dtype=np.uint8,shape=(n,H,W,3))
    with ThreadPoolExecutor(8) as decoders, ThreadPoolExecutor(4) as shard_pool:
        tasks=[shard_pool.submit(scan,k,requests[k],archives[str(k)],images,decoders) for k in SHARDS]
        ordered=sorted(a for task in tasks for a in task.result())
    assert [r[0] for r in ordered]==list(range(n))
    images.flush()
    del images
    pixels=np.load(RGB,allow_pickle=False,mmap_mode="r")
    assert pixels.shape==(n,H,W,3) and pixels.dtype==np.uint8
    for idx,raw,pix,_ in ordered:
        assert hashlib.sha256(pixels[idx].tobytes()).digest()==pix
    del pixels
    # Keep the source identity per image so every flattened camera/time index can be audited.
    data["raw_hash"]=np.stack([np.frombuffer(r[1],np.uint8) for r in ordered])
    data["pixel_hash"]=np.stack([np.frombuffer(r[2],np.uint8) for r in ordered])
    with FILE.open("xb") as stream:
        np.savez_compressed(stream,**data)
    with np.load(FILE,allow_pickle=False) as z:
        for k,v in data.items():
            np.testing.assert_array_equal(z[k],v)
    audits=[r[3] for r in ordered if r[3] is not None]
    assert len(audits)==16
    refs=[OUT/"roster.json",OUT/"inputs.json",OUT/"inputs.npz",V3/"roster.json",RAW,
          *[Path(__file__).with_name(k+".py") for k in ("gsroad_inputs","social70_detect","value70_history","horizon70_context")]]
    root=LAB.parents[1]
    hashes={f.relative_to(root).as_posix():sha(f) for f in refs}
    for k in SHARDS:
        f=LAB/"archives"/f"openscene_sensor_trainval_camera_{k}.tgz"
        hashes[f.relative_to(root).as_posix()]=archives[str(k)]
    info=dict(source=sha(Path(__file__)),roster=sha(OUT/"roster.json"),inputs=sha(OUT/"inputs.json"),
              refs=hashes,archive_hashes=archives,data=sha(FILE),rgb=str(RGB),rgb_sha=digest(RGB),
              raw_images=hashlib.sha256(b"".join(r[1] for r in ordered)).hexdigest(),
              images=n,views=VIEWS,calibration_error=error,pixel_checks=len(audits),
              max_rgb_error=max(audits),indices_identical_to_base=True,shape=[n,H,W,3],
              projection="Native pixels K R^(-1) [I | -T], current rear-axle frame, 1920 x 1080, pinhole.",
              order="Oldest through current; each time L1, R1, L2, R2. RGB uint8 INTER_AREA.",
              windows=len(data["token"]),seconds=time.monotonic()-started)
    with META.open("x",encoding="utf-8") as fp:
        json.dump(info,fp,indent=2,allow_nan=False)
        fp.write("\n")
    print(n,info["rgb_sha"],info["max_rgb_error"],round(info["seconds"],1),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

