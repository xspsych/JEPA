"""Produce three matched road representations plus a fixed smoothing control without labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from gsroad_roster import LAB,OUT,read,sha

sys.path.insert(0,str(LAB.parents[1]))
from qinmeng_worldmodel import gaussian_road as geo

STORE=Path("external/runs/qinmeng-gsroad-v1")


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def tensors(a,ids,dtype=torch.float32):
    return torch.as_tensor(a[ids],device="cuda",dtype=dtype)


def open_data():
    src=read(OUT/"inputs.json")
    feat=read(OUT/"features.json")
    assert src["roster"]==sha(OUT/"roster.json") and feat["inputs"]==sha(OUT/"inputs.json")
    assert sha(OUT/"inputs.npz")==src["data"]
    assert digest(src["rgb"])==src["rgb_sha"] and digest(feat["features"])==feat["digest"]
    with np.load(OUT/"inputs.npz") as data:
        tokens=data["token"]
        np.testing.assert_array_equal(tokens,[r["token"] for r in read(OUT/"roster.json")["rows"]])
        ids=data["indices"]
        proj=data["projection"]
        xy=data["xy"]
    j=(xy-geo.START)/geo.STEP
    assert j.min()>=0 and (j<=(np.asarray(geo.SIZE)-1)).all()
    return tokens,ids,proj,np.load(src["rgb"],mmap_mode="r"),np.load(feat["features"],mmap_mode="r")


@torch.inference_mode()
def main(smoke):
    start=time.monotonic()
    torch.set_num_threads(2)
    tokens,ids,planes,rgb,dino=open_data()
    xy=geo.mesh("cuda")
    n=32 if smoke else len(tokens)
    def alloc(name,channels):
        return np.lib.format.open_memmap(STORE/(name+".part"),mode="w+",dtype="float16",
                                         shape=(n,channels,*geo.SIZE))
    arrays={} if smoke else {k:alloc(k,33) for k in geo.ARMS}
    reports=[]
    for j in range(0,n,6):
        sl=slice(j,min(j+6,n))
        x=tensors(rgb,ids[sl]).permute(0,1,4,2,3).contiguous()/255.
        sem=tensors(dino,ids[sl])
        P=tensors(planes,sl)
        elev,trust,std=geo.planes(x,P,xy)
        sigma=geo.scales(xy,trust,std)
        zero=torch.zeros_like(elev)
        a=geo.lift(x,sem,P,xy,zero,zero,zero)
        b=geo.lift(x,sem,P,xy,elev,trust,std)
        c=geo.splat(b,xy,elev,sigma)
        iso=geo.splat(b,xy,elev,sigma,True)
        visible=b[:,27:28]>0
        supported=trust>.05
        assert (sigma>0).all() and (elev.abs()<=.601).all() and not ((trust==0)&(elev!=0)).any()
        assert torch.equal(b[:,27:],c[:,27:]) and torch.equal(b[:,27:],iso[:,27:])
        for k,y in zip(geo.ARMS,(a,b,c,iso),strict=True):
            assert y.shape[1:]==(33,*geo.SIZE) and torch.isfinite(y).all()
            if not smoke:
                arrays[k][sl]=y.half().cpu().numpy()
        metrics=torch.cat([visible.float(),supported.float(),elev.abs(),trust,
                   (a[:,:27]-b[:,:27]).abs().mean(1,keepdim=True),
                   (b[:,:27]-c[:,:27]).abs().mean(1,keepdim=True)],1).mean((2,3))
        reports.extend(metrics.cpu().tolist())
        if j%120==0:
            print(j,n,round(time.monotonic()-start,2),flush=True)
    print("summary",np.mean(reports,axis=0),flush=True)
    if smoke:
        return
    files={}
    for k in geo.ARMS:
        a=arrays.pop(k)
        a.flush()
        del a
        f=STORE/(k+".npy")
        (STORE/(k+".part")).replace(f)
        files[k]=dict(path=str(f),digest=digest(f))
    meta=dict(source=sha(Path(__file__)),module=sha(Path(geo.__file__)),files=files,windows=n,
              inputs=sha(OUT/"inputs.json"),features=sha(OUT/"features.json"),protocol=sha(OUT/"PROTOCOL.md"),
              channels=["RGB","24 DINO","observation_count/16","current_mask","color_scatter",
                        "estimated_z","trust","height_spread"],depths=geo.LEVELS,
              origin=geo.START,shape=geo.SIZE,spacing=geo.STEP,
              diagnostics=dict(zip(("observed","trust_above_005","mean_abs_z","mean_trust",
                                "feature_delta_AB","feature_delta_BC"),np.mean(reports,axis=0).tolist())),
              peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start)
    (OUT/"projected.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print("sealed",meta["seconds"],meta["peak_mib"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if (OUT/"projected.json").exists() and not args.smoke:
        raise FileExistsError("Preserve projected maps")
    main(args.smoke)
