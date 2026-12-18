"""Run frozen eight-camera readouts on the held-out panel, without labels or point clouds."""
from pathlib import Path
import os
import json
import time
os.environ["HF_HUB_OFFLINE"]="1"
from encoder70_context import network,torch,np,WEIGHT_SHA
from gsroad_inputs import OUT,sha,read,digest,STORE,DINO

from gsroad_project import geo, tensors
from gsroad_eight import join
from gsroad_train import Field, SEEDS

CHANNELS=24
NEW=OUT.parent/"roadmargin-v1"
ARMS=("A8","B8","C8")


@torch.inference_mode()
def encode_panel():
    start=time.monotonic()
    torch.set_num_threads(2)
    src=read(NEW/"panel.json")
    assert src["data"]==sha(NEW/"panel.npz")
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
    dest=STORE/"panel_patches.npy"
    tmp=STORE/"panel_patches.partial"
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
    data=dict(source=sha(Path(__file__)),inputs=sha(NEW/"panel.json"),base=WEIGHT_SHA,pca=meta["meta"],
        channels=CHANNELS,features=str(dest),digest=digest(dest),count=len(rgbs),seconds=time.monotonic()-start,
        peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (NEW/"panel_features.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("ready",data["count"],round(data["seconds"],2),flush=True)



def networks():
    trained=OUT/"trained"
    nets={}
    for k in ARMS:
        meta=read(trained/(k+".json"))
        assert meta["refs"]["code"]==sha(Path(__file__).with_name("gsroad_train.py"))
        assert meta["refs"]["projected"]==sha(OUT/"projected8.json")
        nets[k]=[]
        for seed in SEEDS:
            f=trained/f"{k}_3_{seed}.pt"
            assert sha(f)==meta["weights"][f.name]
            m=Field()
            m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            nets[k].append(m.eval().cuda().to(memory_format=torch.channels_last))
    return nets


@torch.inference_mode()
def predict():
    tic=time.monotonic()
    src=read(NEW/"panel.json")
    cfg=read(NEW/"panel_features.json")
    assert cfg["source"]==sha(Path(__file__)) and cfg["inputs"]==sha(NEW/"panel.json")
    assert digest(cfg["features"])==cfg["digest"] and digest(src["rgb"])==src["rgb_sha"]
    assert sha(NEW/"panel.npz")==src["data"]
    meta=read(OUT/"projected8.json")
    assert meta["module"]==sha(Path(geo.__file__)) and meta["source"]==sha(Path(__file__).with_name("gsroad_eight.py"))
    rgb=np.load(src["rgb"],mmap_mode="r")
    dino=np.load(cfg["features"],mmap_mode="r")
    with np.load(NEW/"panel.npz") as p:
        tokens=p["token"]
        groups=[(p[k+"indices"],p[k+"projection"]) for k in ("","extra_")]
    n=len(tokens)
    assert len(set(tokens))==n and not set(tokens).intersection(r["token"] for r in read(OUT/"roster.json")["rows"])
    for i,p in groups:
        assert i.shape==(n,16) and i.min()>=0 and i.max()<len(rgb) and p.shape==(n,16,3,4)
    xy=geo.mesh("cuda")
    coords=(xy/torch.tensor([60.,32.],device="cuda")).permute(2,0,1)[None].half()
    nets=networks()
    arrays={k:np.empty((n,*geo.SIZE),np.float32) for k in ARMS}
    for j in range(0,n,6):
        sl=slice(j,min(j+6,n))
        def inputs(ids,planes):
            x=tensors(rgb,ids[sl]).permute(0,1,4,2,3).contiguous()/255.
            return x,tensors(dino,ids[sl]),tensors(planes,sl)
        old,new=(inputs(*g) for g in groups)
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
        for k,x in zip(ARMS,(a,b,c),strict=True):
            u=torch.cat((x.half(),coords.expand(len(x),-1,-1,-1)),1).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                sdf=sum(net(u)[0] for net in nets[k])/len(nets[k])
            arrays[k][sl]=sdf.cpu().numpy()
        if not j%180:
            print("forecast",j,n,round(time.monotonic()-tic,1),flush=True)
    assert all(np.isfinite(a).all() for a in arrays.values())
    dest=NEW/"panel_predictions.npz"
    with dest.open("xb") as f:
        np.savez_compressed(f,token=tokens,**arrays)
    info=dict(inputs=sha(NEW/"panel_features.json"),source=sha(Path(__file__)),data=sha(dest),windows=n,
              models={k:sha(OUT/"trained"/(k+".json")) for k in ARMS},seconds=time.monotonic()-tic)
    dest.with_suffix(".json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(info,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    if not (NEW/"panel_features.json").exists():
        encode_panel()
    predict()
