"""Read the frozen evaluation window histories from local camera archives, CPU only."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import inspect
import json
from pathlib import Path, PurePosixPath
import tarfile
import threading
import time

from gsroad_inputs import STORE, LAB, H, W, hc, pv, np, sha, read, digest, threadpool_limits, footprint, CAMS, GEO
from gsroad_extra import VIEWS, HashReader, decode
import gsroad_sensors as sensors

OUT=LAB/"roadmargin-v1"
RGB=STORE/"panel_rgb.npy"
DATA=OUT/"panel.npz"
META=OUT/"panel.json"
ISSUES=[LAB/"failure70-v1"/x for x in ("issued.json","panel/issued.json")]
INDEX=LAB/"archives/test_index.json"
ASSETS=hc.LOCAL/"test-camera-assets.json"


def bindings():
    rows=read(ISSUES[0])["rows"]
    assert len(rows)==708
    rows.update(read(ISSUES[1])["rows"])
    assert len(rows)==1002
    with np.load(GEO/"geometry.npz",allow_pickle=False) as z:
        assert z["token"][1149:].tolist()==list(rows)
    details=inspect.getclosurevars(hc.bind([],rows)).nonlocals["info"]
    assert list(details)==list(rows)
    shards={log:int(k.split("_")[-1]) for k,logs in read(INDEX).items() for log in logs}
    hard={t for t,r in rows.items() if r["panel"]=="hard"}
    assert len(hard)==844
    if any(f.stem not in shards for t,(f,i) in details.items() if t not in hard):
        details={t:w for t,w in details.items() if t in hard}
    assert CAMS==("CAM_L0","CAM_F0","CAM_R0","CAM_B0") and VIEWS==("CAM_L1","CAM_R1","CAM_L2","CAM_R2")
    paths={}
    requests={}
    ids=np.empty((len(details),2,16),np.int32)
    history=[]
    poses=[]
    times=[]
    windows=[]
    for n,(t,(f,i)) in enumerate(details.items()):
        if i is None:
            with f.open("rb") as src:
                raw=hc.SceneReader(src).load()
            m=raw["scene_metadata"]
            assert m["num_history_frames"]==4 and m["initial_token"]==t
            hist=raw["frames"][:4]
            shard="synthetic"
        else:
            assert i>=3
            hist=hc.seq(f)[i-3:i+1]
            shard=shards[f.stem]
        assert len(hist)==4 and hist[-1]["token"]==t
        stamp=np.array([int(h["timestamp"]) for h in hist],np.int64)
        assert (np.diff(stamp)>0).all()
        times.append((stamp-stamp[-1])*1.e-6)
        history.append([h["token"] for h in hist])
        poses.append(pv.det.local_poses(np.stack([pv.det.pose(h,i is None) for h in hist]).astype(float)))
        packet=[]
        for j,h in enumerate(hist):
            frame=[]
            for a,name in enumerate((*CAMS,*VIEWS)):
                cam=h["camera_dict"][name.lower()] if i is None else h["cams"][name]
                path=PurePosixPath(cam["data_path"])
                assert len(path.parts)==3 and path.parts[1]==name and path.suffix==".jpg"
                key=str(path)
                idx=paths.setdefault(key,len(paths))
                ids[n,a//4,4*j+a%4]=idx
                requests.setdefault(shard,{})[key]=idx
                frame.append(cam)
            packet.append(frame)
        windows.append(packet)
    assert len(paths)==sum(map(len,requests.values()))
    data=dict(token=np.asarray(list(details)),indices=ids[:,0],extra_indices=ids[:,1],
              history=np.asarray(history),times=np.stack(times),poses=np.stack(poses),
              paths=np.asarray(list(paths)))
    np.testing.assert_array_equal(np.unique(ids),np.arange(len(paths)))
    return data,windows,requests,hard


def sources(requests):
    assets={PurePosixPath(k).name:v for k,v in read(ASSETS).items()}
    known=read(hc.LOCAL/"original-all-archives.json")
    for file,kind,value in sensors.archives([]):
        if kind=="hard2":
            yield file,value,requests["synthetic"]
    for j in sorted(k for k in requests if k!="synthetic"):
        name=f"openscene_sensor_test_camera_{j}.tgz"
        size,value=assets[name]
        if str(j) in known:
            f=sensors.ROOT/known[str(j)]["path"]
            assert value==known[str(j)]["sha256"]
        else:
            f=next(folder/name for folder in (hc.LOCAL/"archives",LAB/"archives") if (folder/name).is_file())
        assert f.stat().st_size==size,f
        yield f,value,requests[j]


def scan(file,expected,required,images,decoders,claimed,lock):
    tic=time.monotonic()
    pending=deque()
    result=[]
    duplicates=[]
    checks=set()
    with file.open("rb",buffering=1024*1024) as src:
        hashed=HashReader(src)
        with gzip.GzipFile(fileobj=hashed,mode="rb") as zipped:
            with tarfile.open(fileobj=zipped,mode="r|",bufsize=256*1024) as tar:
                for entry in tar:
                    tar.members.clear()
                    key="/".join(entry.name.split("/")[-3:])
                    if not entry.isfile() or key not in required:
                        continue
                    assert 0<entry.size<32*1024*1024
                    blob=tar.extractfile(entry).read()
                    assert len(blob)==entry.size
                    idx=required[key]
                    with lock:
                        unique=idx not in claimed
                        claimed.add(idx)
                    if not unique:
                        duplicates.append((idx,hashlib.sha256(blob).digest()))
                        continue
                    name=key.split("/")[1]
                    pending.append(decoders.submit(decode,blob,images,idx,name not in checks))
                    checks.add(name)
                    if len(pending)>=8:
                        result.append(pending.popleft().result())
            while zipped.read(1024*1024):
                pass
        while hashed.read(1024*1024):
            pass
        assert hashed.hash.hexdigest()==expected,file
    result.extend(task.result() for task in pending)
    print(file.name,len(result),"overlap",len(duplicates),"s",round(time.monotonic()-tic,2),flush=True)
    return result,duplicates


def calibration(data,windows):
    planes=np.empty((len(windows),2,16,3,4),float)
    ray_error=0.
    pixels=np.array([[0.,0.,1.],[960.,540.,1.],[1919.,1079.,1.]])
    for n,window in enumerate(windows):
        for j,frame in enumerate(window):
            pose=data["poses"][n,j]
            c,s=np.cos(pose[2]),np.sin(pose[2])
            R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            pos=np.array([*pose[:2],0.])
            for a,cam in enumerate(frame):
                K=np.asarray(cam["cam_intrinsic"],float)
                rot=np.asarray(cam["sensor2lidar_rotation"],float)
                tr=np.asarray(cam["sensor2lidar_translation"],float)
                M=K@np.linalg.inv(R@rot)
                P=np.column_stack([M,-M@(R@tr+pos)])
                planes[n,a//4,j*4+a%4]=P
                camera=np.linalg.solve(K,pixels.T)*np.array([3.,10.,17.])
                world=R@(rot@camera+tr[:,None])+pos[:,None]
                test=P[:,:3]@world+P[:,3:]
                ray_error=max(ray_error,float(np.abs(test/test[2:]-pixels.T).max()))
    assert ray_error<1.e-7 and np.isfinite(planes).all()
    data.update(projection=planes[:,0],extra_projection=planes[:,1])
    with np.load(LAB/"social70-v2/control.npz") as z1,np.load(pv.OUT/"control.npz") as z2:
        tokens=np.concatenate((z1["token"][1149:],z2["token"]))
        first=np.concatenate((z1["first"][1149:],z2["first"]))
    positions={t:i for i,t in enumerate(tokens)}
    idx=np.array([positions[t] for t in data["token"]])
    xy=footprint(first[idx].astype(float))[:,:,:,1:,:2]
    P=data["projection"][:,12:]
    pix=np.einsum("nvij,nktpj->nktpvi",P[:,:,:,:2],xy)+P[:,None,None,None,:,:,3]
    uv=(pix[...,:2]/pix[...,2:].clip(min=1.e-6)+.5)/[1920,1080]
    vis=(pix[...,2]>1.e-6)&((uv>=0)&(uv<1)).all(-1)
    with np.load(GEO/"geometry.npz") as z:
        np.testing.assert_array_equal(z["token"][1149+idx],data["token"])
        np.testing.assert_array_equal(vis,z["visible"][1149+idx,:,:,1:])
        error=float(abs(z["uv"][1149+idx,:,:,1:][vis]-uv[vis]).max())
    assert error<1.e-5
    print("Projection checks",ray_error,error,flush=True)
    return ray_error,error


def main():
    tic=time.monotonic()
    if META.exists() or DATA.exists() or RGB.exists():
        raise FileExistsError("Preserve existing outputs")
    OUT.mkdir(exist_ok=True,parents=True)
    hc.cv2.setNumThreads(1)
    data,windows,requests,hard=bindings()
    jobs=list(sources(requests))
    shape=(len(data["paths"]),H,W,3)
    print("Bound",len(windows),"windows",shape,len(jobs),"archives",flush=True)
    images=np.lib.format.open_memmap(RGB,mode="w+",dtype=np.uint8,shape=shape)
    claimed=set()
    lock=threading.Lock()
    with ThreadPoolExecutor(7) as decoders,ThreadPoolExecutor(6) as streams:
        tasks=[streams.submit(scan,*job,images,decoders,claimed,lock) for job in jobs]
        ray_error,error=calibration(data,windows)
        result=[task.result() for task in tasks]
    ordered=sorted(row for rows,_ in result for row in rows)
    duplicates=[row for _,rows in result for row in rows]
    assert [r[0] for r in ordered]==list(range(shape[0])),(len(ordered),shape)
    assert all(ordered[i][1]==value for i,value in duplicates)
    images.flush()
    del images
    pixels=np.load(RGB,allow_pickle=False,mmap_mode="r")
    assert pixels.shape==shape and pixels.dtype==np.uint8
    for idx,raw,pix,_ in ordered:
        assert hashlib.sha256(pixels[idx].tobytes()).digest()==pix
    del pixels
    data["raw_hash"]=np.stack([np.frombuffer(r[1],np.uint8) for r in ordered])
    data["pixel_hash"]=np.stack([np.frombuffer(r[2],np.uint8) for r in ordered])
    with DATA.open("xb") as stream:
        np.savez_compressed(stream,**data)
    with np.load(DATA,allow_pickle=False) as z:
        for k,v in data.items():
            np.testing.assert_array_equal(z[k],v)
    audits=[r[3] for r in ordered if r[3] is not None]
    refs=[*ISSUES,INDEX,ASSETS,GEO/"geometry.npz",LAB/"social70-v2/control.npz",pv.OUT/"control.npz",
          *[Path(__file__).with_name(k+".py") for k in ("gsroad_inputs","gsroad_extra","gsroad_sensors",
            "social70_detect","value70_history","horizon70_context","social70_panel_vision")]]
    info=dict(source=sha(Path(__file__)),refs={f.relative_to(sensors.ROOT).as_posix():sha(f) for f in refs},
              archive_hashes={f.relative_to(sensors.ROOT).as_posix():v for f,v,_ in jobs},
              data=sha(DATA),rgb=str(RGB),rgb_sha=digest(RGB),images=shape[0],shape=shape,
              views=CAMS,extra_views=VIEWS,windows=len(windows),hard=len(hard),regular=len(windows)-len(hard),
              overlap_checked=len(duplicates),pixel_checks=len(audits),max_rgb_error=max(audits),
              calibration_error=ray_error,geometry_uv_error=error,seconds=time.monotonic()-tic,
              order="Each group oldest to current, four cameras per step. Shared RGB uint8 INTER_AREA.",
              projection="Native 1920x1080 pixels, current rear-axle frame. Four history times only.")
    with META.open("x",encoding="utf-8") as stream:
        json.dump(info,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("Done",info["windows"],info["rgb_sha"],info["seconds"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
