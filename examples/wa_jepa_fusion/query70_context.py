"""Freeze spatial WA-JEPA patches with a train-only PCA and signed 8-bit quantization."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time

from threadpoolctl import threadpool_limits
import horizon70_context as hc
import social70_panel_vision as panel
from horizon70_context import LAB, CAMS, torch, np, cv2, read, save, sha, write, checksum

OUT=LAB/"query70-b"
LARGE=Path("external/runs/qinmeng-query70-b")
SHAPE=(2151,4,2,16,32,64)
SEED=70077


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def frozen_inputs():
    train=read(hc.SRC/"roster.json")["samples"]
    ev=read(hc.ISSUE)["rows"]
    added,_=panel.roster()
    old=read(hc.OUT/"context.json")
    extra=read(panel.OUT/"vision.json")
    index=read(hc.RUN/"cache-index.json")
    assert old["source"]["train"]==sha(hc.SRC/"roster.json")
    assert old["source"]["eval"]==sha(hc.ISSUE)
    assert old["source"]["prior"]==sha(hc.RUN/"cache-index.json")
    assert sha(Path(hc.__file__))==old["source"]["code"]==extra["source"]["wa"]
    assert sha(Path(panel.__file__))==extra["code"] and sha(panel.PANEL)==extra["panel"]
    assert index["checkpoint"]==hc.WEIGHTS==extra["wa"]["checkpoint_sha256"]==old["source"]["checkpoint"]
    assert tuple(hc.native.CAMS)==CAMS
    tokens=[r["token"] for r in train]+list(ev)+list(added)
    assert len(set(tokens))==len(tokens)==SHAPE[0]
    reference=[]
    for path,key in [(hc.OUT/"context.npz",old["data"]),(panel.OUT/"context.npz",extra["context"])]:
        assert sha(path)==key
        with np.load(path,allow_pickle=False) as z:
            assert z["token"].tolist()==tokens[len(reference):len(reference)+len(z["token"])]
            reference.extend(z["x"])
    assert len(reference)==len(tokens)
    cached={j:hc.RUN/"observations"/(s["token"]+".npy") for j,s in enumerate(train) if s["token"] in index["contexts"]}
    fit=[j for j in cached if train[j]["split"]=="fit"]
    assert len(cached)==356 and len(fit)==220
    for j,path in cached.items():
        assert digest(path)==index["contexts"][tokens[j]]
    inputs=dict(code=sha(Path(__file__)),legacy=sha(hc.OUT/"context.json"),panel=sha(panel.OUT/"vision.json"),
                cache=old["source"]["prior"],checkpoint=hc.WEIGHTS,fit=checksum([tokens[i] for i in fit]),
                cameras=CAMS,seed=SEED,torch=str(torch.__version__),numpy=str(np.__version__))
    return tokens,cached,fit,np.stack(reference),inputs,hc.bind(train,{**ev,**added})


def load(file):
    obs=np.load(file,allow_pickle=False,mmap_mode="r")
    assert obs.shape==(4,2,16,32,512) and obs.dtype==np.float32
    return obs


def calibration(cached,fit):
    # One uniform draw of 64 different patches per view and temporal position.
    rng=np.random.default_rng(SEED)
    x=np.empty((len(fit),8,64,512),np.float32)
    for row,j in enumerate(fit):
        view=load(cached[j]).reshape(8,512,512)
        for k in range(8):
            x[row,k]=view[k,rng.choice(512,size=64,replace=False)]
    x=x.reshape(-1,512)
    mean=x.mean(0,dtype=np.float64).astype(np.float32)
    x-=mean
    covariance=x.T@x/(len(x)-1)
    eig,vec=np.linalg.eigh(covariance.astype(np.float64))
    basis=vec[:,-64:][:,::-1].copy()
    basis*=np.sign(basis[np.abs(basis).argmax(0),np.arange(64)])
    basis=basis.astype(np.float32)
    y=x@basis
    std=y.std(0,dtype=np.float64,ddof=1).astype(np.float32)
    cap=np.maximum(5.*std,np.quantile(np.abs(y),.9999,axis=0)).astype(np.float32)
    scale=cap/127.
    assert np.isfinite(scale).all() and (scale>0).all()
    np.testing.assert_allclose(basis.T@basis,np.eye(64),atol=1.e-5)
    return dict(mean=mean,basis=basis,center=mean@basis,std=std,scale=scale),float(eig[-64:].sum()/eig.sum())


@torch.inference_mode()
def encode(net,images):
    # Same path as horizon70_context.pool, before that function's spatial reduction.
    x=torch.from_numpy(np.stack(images)).cuda().permute(0,1,2,5,3,4).float().div_(255.).mul_(2.).sub_(1.).contiguous()
    n=len(x)
    clip=net._make_full_clip(x,x.new_zeros((n,net.num_future_frames,*x.shape[2:])))
    masks=net.mask_sampler.full_future_mask(n,device=clip.device)
    z=net._encode_scene_context(clip,masks.masks_x[0],n)
    assert z.shape==(n,4096,512)
    return z.reshape(n,4,2,16,32,512).float()


@torch.inference_mode()
def main():
    clock=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    LARGE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    tokens,cached,fit,reference,source,images=frozen_inputs()
    stats,retained=calibration(cached,fit)
    print("PCA",len(fit),"fit windows, variance",retained,flush=True)
    meta=OUT/"context.npz"
    write(meta,token=np.array(tokens),fit_index=np.array(fit),**stats)
    version=checksum([source,sha(meta)])
    path=LARGE/"context.npy"
    progress=OUT/"context-progress.json"
    errors=np.full(len(tokens),-1.,float)
    clips=np.zeros(len(tokens),int)
    mse=np.zeros(len(tokens),float)
    if path.exists() and progress.exists():
        state=read(progress)
        assert state["version"]==version
        errors[:]=state["errors"]
        clips[:]=state["clips"]
        mse[:]=state["mse"]
        data=np.load(path,mmap_mode="r+")
    else:
        data=np.lib.format.open_memmap(path,mode="w+",dtype=np.int8,shape=SHAPE)
    assert data.shape==SHAPE and data.dtype==np.int8
    gpu={k:torch.from_numpy(v).cuda() for k,v in stats.items()}
    def store(indices,z):
        pooled=z.mean((3,4)).cpu().numpy()
        err=np.abs(pooled-reference[indices]).max(axis=(1,2,3))
        assert np.max(err)<.0005,(indices,err)
        p=(z-gpu["mean"])@gpu["basis"]
        q=p/gpu["scale"]
        v=q.round().clamp(-127,127)
        quant=(v*gpu["scale"]-p)/gpu["std"]
        mse[indices]=quant.square().flatten(1).mean(1).cpu().numpy()
        clips[indices]=(q.abs()>127).flatten(1).sum(1).cpu().numpy()
        assert np.isfinite(mse[indices]).all()
        data[indices]=v.to(torch.int8).cpu().numpy()
        errors[indices]=err
    def checkpoint():
        data.flush()
        save(progress,dict(version=version,path=str(path),errors=errors.tolist(),clips=clips.tolist(),mse=mse.tolist()))
    old=[j for j in cached if errors[j]<0]
    for start in range(0,len(old),4):
        indices=old[start:start+4]
        store(indices,torch.from_numpy(np.stack([load(cached[j]) for j in indices])).cuda())
    checkpoint()
    print("cached",len(cached),"max error",errors[list(cached)].max(),"startup",round(time.monotonic()-clock,2),flush=True)
    net,model=hc.native.load_model()
    assert model["checkpoint_sha256"]==hc.WEIGHTS and net.num_cameras==4
    order=[j for j in range(len(tokens)) if errors[j]<0]
    t0=time.monotonic()
    with ThreadPoolExecutor(4) as workers:
        jobs={}
        for i in range(0,len(order),2):
            for k in range(i,min(i+12,len(order))):
                if k not in jobs:
                    jobs[k]=workers.submit(images,tokens[order[k]])
            indices=order[i:i+2]
            values=encode(net,[jobs.pop(k).result() for k in range(i,i+len(indices))])
            store(indices,values)
            count=i+len(indices)
            if count==20 or count%100==0 or count==len(order):
                checkpoint()
                print("GPU",count,len(order),"seconds",round(time.monotonic()-t0,3),"error",float(errors.max()),flush=True)
    del net
    checkpoint()
    assert (errors>=0).all() and np.isfinite(errors).all()
    del data
    meta_out=dict(path=str(path),data=digest(path),meta=sha(meta),source=source,code=source["code"],
                  shape=SHAPE,dtype="int8",model=model,pca_fit_windows=len(fit),pca_fit_patches=len(fit)*512,
                  pca_retained=retained,reused=len(cached),extracted=len(tokens)-len(cached),
                  pooled_max_error=float(errors.max()),clipped_fraction=float(clips.sum()/np.prod(SHAPE)),
                  quantization_rmse_in_std=float(np.sqrt(mse.mean())),seconds=time.monotonic()-clock,
                  layout="window,camera,time,row,column,channel",
                  decode="centered PCA = q * scale, standardized PCA = q * scale / std, raw PCA = q * scale + center")
    save(OUT/"context.json",meta_out)
    print("complete",meta_out,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2,user_api="blas"):
        main()
