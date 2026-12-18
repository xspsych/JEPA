"""Incremental eight-camera comparison with all four extra views in the local archives."""
from pathlib import Path
import os
import json
import time
os.environ["HF_HUB_OFFLINE"]="1"
from encoder70_context import network,torch,np,WEIGHT_SHA
from gsroad_inputs import OUT,sha,read,digest,STORE,DINO

CHANNELS=24


@torch.inference_mode()
def encode_extra():
    start=time.monotonic()
    torch.set_num_threads(2)
    src=read(OUT/"extra.json")
    assert src["inputs"]==sha(OUT/"inputs.json")
    assert digest(src["rgb"])==src["rgb_sha"]
    assert sha(DINO/"context.json")==read(OUT/"inputs.json")["dino"]
    meta=read(DINO/"context.json")
    assert sha(DINO/"context.npz")==meta["meta"] and meta["checkpoint"]==WEIGHT_SHA
    with np.load(DINO/"context.npz") as z:
        mean,basis,std=[torch.tensor(z[k],device="cuda") for k in ("mean","basis","std")]
        info=read(OUT/"roster.json")
        assert set(z["token"][z["fit_index"]])<={r["token"] for r in info["rows"] if r["split"]=="fit"}
    model,(mu,sigma)=network()
    rgbs=np.load(src["rgb"],mmap_mode="r",allow_pickle=False)
    dest=STORE/"patches8.npy"
    tmp=STORE/"patches8.partial"
    code=np.lib.format.open_memmap(tmp,mode="w+",shape=(len(rgbs),CHANNELS,16,32),dtype=np.float16)
    def infer(x):
        x=torch.as_tensor(x.copy(),device="cuda").permute(0,3,1,2).float()/255.
        x=torch.nn.functional.interpolate(x,size=(224,448),mode="bilinear",align_corners=False)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            f=model.forward_features((x-mu)/sigma)[:,5:]
        p=(f.float()-mean)@basis[:,:CHANNELS]/std[:CHANNELS]
        return p.clamp(-7,7).transpose(1,2).reshape(len(x),CHANNELS,16,32).half().cpu().numpy()
    # Independent check that the same code reproduces the four-view features.
    old=np.load(read(OUT/"inputs.json")["rgb"],mmap_mode="r")
    bank=np.load(read(OUT/"features.json")["features"],mmap_mode="r")
    np.testing.assert_array_equal(infer(old[:32]),bank[:32])
    for j in range(0,len(rgbs),32):
        a=rgbs[j:j+32]
        p=infer(a)
        if not j:
            np.testing.assert_array_equal(p,infer(a))
        assert np.isfinite(p).all()
        code[j:j+len(p)]=p
        if j%1024==0:
            print(j,len(code),round(time.monotonic()-start,2),flush=True)
    code.flush()
    del code
    tmp.replace(dest)
    data=dict(source=sha(Path(__file__)),inputs=sha(OUT/"extra.json"),base=WEIGHT_SHA,pca=meta["meta"],
        channels=CHANNELS,features=str(dest),digest=digest(dest),count=len(rgbs),seconds=time.monotonic()-start,
        peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (OUT/"features8.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("ready",data["count"],round(data["seconds"],2),flush=True)


from gsroad_project import geo,tensors,open_data


def join(left,right):
    # Each side sees 16 images per window. Counts and scatter are scaled to the same 0..1 range.
    a,b=left[:,27:28],right[:,27:28]
    den=(a+b).clamp_min(1./16)
    mix=(left*a+right*b)/den
    return torch.cat([mix[:,:27],.5*(a+b),torch.maximum(left[:,28:29],right[:,28:29]),
                      mix[:,29:30],left[:,30:]],1)


@torch.inference_mode()
def project():
    tic=time.monotonic()
    tokens,ids,planes,rgb,dino=open_data()
    ex=read(OUT/"extra.json")
    ef=read(OUT/"features8.json")
    assert digest(ex["rgb"])==ex["rgb_sha"] and sha(OUT/"extra.npz")==ex["data"]
    assert digest(ef["features"])==ef["digest"]
    assert ef["source"]==sha(Path(__file__)) and ef["inputs"]==sha(OUT/"extra.json")
    rgb2=np.load(ex["rgb"],mmap_mode="r")
    din2=np.load(ef["features"],mmap_mode="r")
    with np.load(OUT/"extra.npz") as pkt:
        np.testing.assert_array_equal(pkt["token"],tokens)
        np.testing.assert_array_equal(pkt["indices"],ids)
        planes2=pkt["projection"]
    n=len(tokens)
    arrays={k:np.lib.format.open_memmap(STORE/(k+".part"),mode="w+",dtype="float16",
          shape=(n,33,*geo.SIZE)) for k in ("A8","B8","C8")}
    xy=geo.mesh("cuda")
    reports=[]
    for j in range(0,n,6):
        sl=slice(j,min(j+6,n))
        def inputs(r,d,p):
            x=tensors(r,ids[sl]).permute(0,1,4,2,3).contiguous()/255.
            return x,tensors(d,ids[sl]),tensors(p,sl)
        old=inputs(rgb,dino,planes)
        new=inputs(rgb2,din2,planes2)
        z1,t1,s1=geo.planes(old[0],old[2],xy)
        z2,t2,s2=geo.planes(new[0],new[2],xy)
        denom=(t1+t2).clamp_min(.0001)
        z=(z1*t1+z2*t2)/denom
        trust=torch.maximum(t1,t2)
        std=torch.where(t1+t2>0,(s1*t1+s2*t2)/denom,s1)
        zero=torch.zeros_like(z)
        def lift(h,t,s):
            l=geo.lift(*old,xy,h,t,s)
            r=geo.lift(*new,xy,h,t,s)
            return join(l,r)
        a=lift(zero,zero,zero)
        b=lift(z,trust,std)
        c=geo.splat(b,xy,z,geo.scales(xy,trust,std))
        for k,x in zip(arrays,(a,b,c),strict=True):
            assert torch.isfinite(x).all()
            arrays[k][sl]=x.half().cpu().numpy()
        reports.extend(torch.cat([(b[:,27:28]>0).float(),(trust>.05).float(),z.abs(),trust],
                                1).mean((2,3)).cpu().tolist())
        if j%180==0:
            print("projected",j,n,round(time.monotonic()-tic,1),flush=True)
    files={}
    for k in list(arrays):
        a=arrays.pop(k)
        a.flush()
        del a
        f=STORE/(k+".npy")
        (STORE/(k+".part")).replace(f)
        files[k]=dict(path=str(f),digest=digest(f))
    meta=dict(source=sha(Path(__file__)),module=sha(Path(geo.__file__)),files=files,windows=n,
              inputs=sha(OUT/"extra.json"),features=sha(OUT/"features8.json"),base=sha(OUT/"projected.json"),
              protocol=sha(OUT/"EIGHT.md"),shape=geo.SIZE,origin=geo.START,
              diagnostics=dict(zip(("observed","trust_above_005","mean_abs_z","mean_trust"),
                                     np.mean(reports,axis=0).tolist())),seconds=time.monotonic()-tic)
    (OUT/"projected8.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(meta["diagnostics"],round(meta["seconds"],1))


if __name__=="__main__":
    if (OUT/"projected8.json").exists():
        raise FileExistsError("No overwrite")
    if not (OUT/"features8.json").exists():
        encode_extra()
    project()
