"""Single-frame patch descriptors before any temporal aggregation, all variants share these."""
from pathlib import Path
import os
import json
import time
os.environ["HF_HUB_OFFLINE"]="1"
from encoder70_context import network,torch,np,WEIGHT_SHA
from gsroad_inputs import OUT,sha,read,digest,STORE,DINO

CHANNELS=24


@torch.inference_mode()
def main():
    start=time.monotonic()
    torch.set_num_threads(2)
    src=read(OUT/"inputs.json")
    assert digest(src["rgb"])==src["rgb_sha"]
    assert sha(DINO/"context.json")==src["dino"]
    meta=read(DINO/"context.json")
    assert sha(DINO/"context.npz")==meta["meta"] and meta["checkpoint"]==WEIGHT_SHA
    with np.load(DINO/"context.npz") as z:
        mean,basis,std=[torch.tensor(z[k],device="cuda") for k in ("mean","basis","std")]
        info=read(OUT/"roster.json")
        assert set(z["token"][z["fit_index"]])<={r["token"] for r in info["rows"] if r["split"]=="fit"}
    model,(mu,sigma)=network()
    rgbs=np.load(src["rgb"],mmap_mode="r",allow_pickle=False)
    dest=STORE/"patches.npy"
    tmp=STORE/"patches.partial"
    code=np.lib.format.open_memmap(tmp,mode="w+",shape=(len(rgbs),CHANNELS,16,32),dtype=np.float16)
    def infer(x):
        x=torch.as_tensor(x.copy(),device="cuda").permute(0,3,1,2).float()/255.
        x=torch.nn.functional.interpolate(x,size=(224,448),mode="bilinear",align_corners=False)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            f=model.forward_features((x-mu)/sigma)[:,5:]
        p=(f.float()-mean)@basis[:,:CHANNELS]/std[:CHANNELS]
        return p.clamp(-7,7).transpose(1,2).reshape(len(x),CHANNELS,16,32).half().cpu().numpy()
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
    data=dict(source=sha(Path(__file__)),inputs=sha(OUT/"inputs.json"),base=WEIGHT_SHA,pca=meta["meta"],
        channels=CHANNELS,features=str(dest),digest=digest(dest),count=len(rgbs),seconds=time.monotonic()-start,
        peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (OUT/"features.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("ready",data["count"],round(data["seconds"],2),flush=True)


if __name__=="__main__":
    if (OUT/"features.json").exists():
        raise FileExistsError("Already extracted")
    main()
