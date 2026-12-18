"""Pool native frozen WA-JEPA visual history tokens. Only current and past images."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import time

from navhard_infer import SceneReader, LOCAL, WEIGHTS, load_original, native, torch, np
from generate import cv2, Image
from peer_rank_paths import LAB, sha, read, DEST as PRIOR, checksum
from continual_inputs import RUN, SCHEDULE, CAMS, save
from signal_gate import ROOTS

OUT=LAB/"horizon70-v1"
SRC=LAB/"value70-v3"
ISSUE=LAB/"rank70-v5/rescue/issued.json"
ROOTS_ALL=(*ROOTS,LOCAL/"data/original-sensors",LAB/"navtest-qinmeng-v1/sparse/images",
           *LAB.glob("*/images"),*LAB.glob("*/*/images"))


@lru_cache(4)
def seq(file):
    return load_original(file)


@lru_cache(512)
def resolve(path):
    return next(p/path for p in ROOTS_ALL if (p/path).is_file())


@lru_cache(128)
def picture(path):
    with Image.open(path) as im:
        pixels=cv2.resize(np.asarray(im),(512,256),interpolation=cv2.INTER_AREA)
    assert pixels.shape==(256,512,3)
    return pixels


def bind(train,ev):
    info={r["token"]:(Path(r["file"]),r["i"]) for r in train}
    originals=read(LOCAL/"original-image-manifest.json")
    regular=read(PRIOR/"regular.json")
    shard={r["token"]:r for r in read(LAB/"navtest-qinmeng-v1/shard30/predictions.json")}
    sources={r["token"]:r["source"] for f in (LOCAL/"stage2-cache-sources").glob("*.json") for r in (read(f),)}
    for t,r in ev.items():
        if r["panel"]=="hard":
            if r["stage"]==1:
                info[t]=LOCAL/"data/synthetic-scenes"/sources[t],None
            else:
                log=originals[t]["log"]
                file=next(p/(log+".pkl") for p in (LOCAL/"data/logs",LAB/"data/logs",LAB.parent/"wa-jepa-official/data/logs")
                          if (p/(log+".pkl")).is_file())
                info[t]=file,next(i for i,f in enumerate(seq(file)) if f["token"]==t)
        elif t in regular:
            info[t]=(LAB.parent/regular[t]["source"],regular[t]["i"])
        else:
            info[t]=(LAB.parent/"wa-jepa-official/data/logs"/(shard[t]["log"]+".pkl"),shard[t]["index"])
    def images(t):
        file,i=info[t]
        if i is None:
            with file.open("rb") as src:
                raw=SceneReader(src).load()
            assert raw["scene_metadata"]["num_history_frames"]==4
            hist=raw["frames"][:4]
            paths=[LOCAL/"data/synthetic-sensors"/f["camera_dict"][c.lower()]["data_path"] for f in hist for c in CAMS]
        else:
            assert i>=3
            hist=seq(file)[i-3:i+1]
            paths=[resolve(f["cams"][c]["data_path"]) for f in hist for c in CAMS]
        assert hist[-1]["token"]==t and len(paths)==16
        return np.stack([picture(path) for path in paths]).reshape(4,4,256,512,3)
    return images


def cached(train):
    meta=read(RUN/"cache-index.json")
    assert meta["schedule"]==sha(SCHEDULE) and meta["checkpoint"]==WEIGHTS
    pooled={}
    for r in train:
        t=r["token"]
        if t not in meta["contexts"]:
            continue
        plan=RUN/"frozen-plans"/(t+".json")
        p=RUN/"observations"/(t+".npy")
        assert sha(p)==meta["contexts"][t] and sha(plan)==meta["plans"][t]
        prior=read(plan)
        hist=seq(Path(r["file"]))[r["i"]-3:r["i"]+1]
        assert prior["history_tokens"]==[f["token"] for f in hist] and prior["checkpoint"]==WEIGHTS
        assert prior["log"]==r["log"] and prior["frame"]==r["i"] and prior["token"]==t
        z=np.load(p,mmap_mode="r",allow_pickle=False)
        assert z.shape==(4,2,16,32,512) and z.dtype==np.float32
        pooled[t]=z.mean((2,3),dtype=np.float64).astype(np.float32)
    assert len(pooled)==356
    return pooled


def write(file,**data):
    tmp=file.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream,**data)
    tmp.replace(file)


@torch.inference_mode()
def pool(net,images):
    x=torch.from_numpy(np.stack(images)).cuda().permute(0,1,2,5,3,4).float().div_(255.).mul_(2.).sub_(1.).contiguous()
    n=len(x)
    clip=net._make_full_clip(x,x.new_zeros((n,net.num_future_frames,*x.shape[2:])))
    m=net.mask_sampler.full_future_mask(n,device=clip.device)
    z=net._encode_scene_context(clip,m.masks_x[0],n)
    assert z.shape==(n,4096,512)
    y=z.reshape(n,4,2,16,32,512).float().mean((3,4)).cpu().numpy()
    assert np.isfinite(y).all()
    return y


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    entries=OUT/"context-parts"
    entries.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    assert tuple(native.CAMS)==CAMS
    train=read(SRC/"roster.json")["samples"]
    ev=read(ISSUE)["rows"]
    tokens=[r["token"] for r in train]+list(ev)
    assert len(set(tokens))==len(tokens)==1857
    source=dict(train=sha(SRC/"roster.json"),eval=sha(ISSUE),checkpoint=WEIGHTS,cameras=CAMS,
                prior=sha(RUN/"cache-index.json"),code=sha(Path(__file__)),torch=str(torch.__version__))
    version=checksum(source)
    net,info=native.load_model()
    assert info["checkpoint_sha256"]==WEIGHTS and net.num_cameras==4
    images=bind(train,ev)
    saved=cached(train)
    print("cached",len(saved),flush=True)
    control=list(saved)[:2]
    fresh=pool(net,[images(t) for t in control])
    diff=float(abs(fresh-np.stack([saved[t] for t in control])).max())
    print("cache control maximum",diff,flush=True)
    assert diff<.02
    order=list(ev)+[r["token"] for r in train]
    pool_data=dict(saved)
    for t in order:
        p=entries/(t+".npz")
        if p.is_file():
            with np.load(p) as z:
                if z["version"].item()==version and z["token"].item()==t:
                    pool_data[t]=z["x"]
    todo=[t for t in order if t not in pool_data]
    clock=time.monotonic()
    with ThreadPoolExecutor(4) as threads:
        futures={}
        for i in range(0,len(todo),2):
            for j in range(i,min(len(todo),i+12)):
                if j not in futures:
                    futures[j]=threads.submit(images,todo[j])
            names=todo[i:i+2]
            values=pool(net,[futures.pop(k).result() for k in range(i,i+len(names))])
            for t,x in zip(names,values,strict=True):
                pool_data[t]=x
                write(entries/(t+".npz"),token=t,x=x,version=version)
            step=i+len(names)
            if step==20 or step%100==0 or step==len(todo):
                print("new",step,"of",len(todo),"seconds",round(time.monotonic()-clock,3),flush=True)
    x=np.stack([pool_data[t] for t in tokens])
    assert x.shape==(1857,4,2,512) and np.isfinite(x).all()
    dest=OUT/"context.npz"
    write(dest,token=np.array(tokens),x=x)
    save(OUT/"context.json",dict(data=sha(dest),source=source,model=info,shape=x.shape,
        reused=len(saved),live=len(tokens)-len(saved),controls=control,max_error=diff,
        seconds=time.monotonic()-clock,precision="TF32, pool in float32"))
    print("completed",x.shape,flush=True)


if __name__=="__main__":
    main()
