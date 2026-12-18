"""Bind the four historical cameras and calibrations before any label use."""
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from gsroad_roster import OUT,V3,LAB,sha,read
from query70_geometry import np,pv,CAMS,hc,footprint,project,threadpool_limits

STORE=Path("external/runs/qinmeng-gsroad-v1")
H,W=192,352
DINO=LAB/"encoder70-v1"
GEO=LAB/"query70-b"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def decode(path):
    a=path.read_bytes()
    im=hc.cv2.imdecode(np.frombuffer(a,np.uint8),hc.cv2.IMREAD_COLOR)
    assert im.shape==(1080,1920,3),path
    return hc.cv2.resize(im,(W,H),interpolation=hc.cv2.INTER_AREA)[...,::-1],hashlib.sha256(a).digest()


def main():
    tic=time.monotonic()
    hc.cv2.setNumThreads(1)
    STORE.mkdir(exist_ok=True,parents=True)
    rows=read(OUT/"roster.json")["rows"]
    tokens=[r["token"] for r in rows]
    records=read(V3/"roster.json")["samples"]
    assert tokens==[r["token"] for r in records]
    f=LAB/"social70-v2/control.npz"
    assert sha(f)==read(f.with_suffix(".json"))["data"]
    with np.load(f) as z:
        np.testing.assert_array_equal(z["token"][:len(tokens)],tokens)
        first=z["first"][:len(tokens)]
    xy=footprint(first)[:,:,:,1:,:2]
    ids,poses,times,planes=[],[],[],[]
    paths={}
    for item in records:
        i=item["i"]
        hist=hc.seq(Path(item["file"]))[i-3:i+1]
        assert len(hist)==4 and hist[-1]["token"]==item["token"]
        pose=pv.det.local_poses(np.stack([pv.det.pose(h,False) for h in hist]))
        times.append([(int(h["timestamp"])-int(hist[-1]["timestamp"]))*1.e-6 for h in hist])
        poses.append(pose)
        local=[]
        mapping=[]
        for j,h in enumerate(hist):
            c,s=np.cos(pose[j,2]),np.sin(pose[j,2])
            R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            tr=np.array([*pose[j,:2],0.])
            for name in CAMS:
                cam=h["cams"][name]
                path=hc.resolve(cam["data_path"])
                local.append(paths.setdefault(path,len(paths)))
                K=np.asarray(cam["cam_intrinsic"],float)
                T=R@np.asarray(cam["sensor2lidar_translation"])+tr
                M=K@np.linalg.inv(R@np.asarray(cam["sensor2lidar_rotation"]))
                mapping.append(np.column_stack((M,-M@T)))
        ids.append(local)
        planes.append(mapping)
    times=np.asarray(times)
    planes=np.stack(planes)
    assert np.isfinite(planes).all() and (np.diff(times,axis=1)>0).all()
    assert np.all(times[:,-1]==0) and planes.shape==(len(rows),16,3,4)
    # Match the archived corner rays, without using any map or future sensor.
    with np.load(GEO/"geometry.npz") as z:
        np.testing.assert_array_equal(z["token"][:len(tokens)],tokens)
        pix=np.einsum("nvij,nktpj->nktpvi",planes[:,12:,:,:2],xy)+planes[:,None,None,None,12:,:,3]
        uv=(pix[...,:2]/pix[...,2:].clip(min=1.e-6)+.5)/[1920,1080]
        vis=(pix[...,2]>1.e-6)&((uv>=0)&(uv<1)).all(-1)
        np.testing.assert_array_equal(vis,z["visible"][:len(rows),:,:,1:])
        err=float(abs(z["uv"][:len(rows),:,:,1:][vis]-uv[vis]).max())
        assert err<1.e-5
    dino=read(DINO/"context.json")
    assert tuple(read(GEO/"context.json")["source"]["cameras"])==tuple(CAMS)
    assert sha(DINO/"context.npz")==dino["meta"] and digest(dino["path"])==dino["data"]
    with np.load(DINO/"context.npz") as z:
        np.testing.assert_array_equal(z["token"][:len(tokens)],tokens)
        assert all(rows[j]["split"]=="fit" for j in z["fit_index"])
    print("calibrations",len(rows),"images",len(paths),"uv max",err,flush=True)
    tmp=STORE/"rgb.partial"
    a=np.lib.format.open_memmap(tmp,dtype=np.uint8,mode="w+",shape=(len(paths),H,W,3))
    seen=hashlib.sha256()
    pathlist=list(paths)
    with ThreadPoolExecutor(6) as pool:
        for k in range(0,len(paths),64):
            for q,(im,h) in enumerate(pool.map(decode,pathlist[k:k+64]),k):
                a[q]=im
                seen.update(h)
            if k%1024==0:
                print(k,len(paths),round(time.monotonic()-tic,2),flush=True)
    a.flush()
    del a
    dst=STORE/"rgb.npy"
    tmp.replace(dst)
    file=OUT/"inputs.npz"
    np.savez_compressed(file,token=tokens,indices=ids,poses=poses,times=times,projection=planes,xy=xy)
    meta=dict(source=sha(Path(__file__)),data=sha(file),roster=sha(OUT/"roster.json"),rgb=str(dst),
        rgb_sha=digest(dst),raw_images=seen.hexdigest(),images=len(paths),dino=sha(DINO/"context.json"),
        georef=sha(GEO/"geometry.json"),calibration_error=err,views=CAMS,
        seconds=time.monotonic()-tic,grid_origin=[-4,-16],grid_resolution_m=.5,shape=[128,64])
    (OUT/"inputs.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(len(tokens),len(paths),round(meta["seconds"],1),flush=True)


if __name__=="__main__":
    if (OUT/"inputs.json").exists():
        raise FileExistsError("Already extracted")
    with threadpool_limits(limits=1):
        main()
