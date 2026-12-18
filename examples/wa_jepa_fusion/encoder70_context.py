"""Align a local frozen DINOv2-S/14-reg4 encoder to the WA observation packets."""
from pathlib import Path
import sys
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

import query70_context as wa
from query70_context import LAB, np, torch, cv2, read, save, sha, write, digest, threadpool_limits

OUT = LAB / "encoder70-v1"
EXT = Path("external")
WEIGHT = EXT / "checkpoints/model.safetensors"
WEIGHT_SHA = "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"
ARCH = "vit_small_patch14_reg4_dinov2.lvd142m"
LARGE = EXT / "runs/qinmeng-encoder70-v1"


def network():
    sys.path.insert(0, str(EXT / "cache/fpd-win"))
    import timm
    from safetensors.torch import load_file
    from timm.layers import resample_abs_pos_embed
    assert timm.__version__ == "1.0.22" and digest(WEIGHT) == WEIGHT_SHA
    model = timm.create_model(ARCH, pretrained=False, img_size=(224, 448), num_classes=0)
    assert model.num_prefix_tokens == 5 and model.no_embed_class
    weights = load_file(str(WEIGHT))
    assert weights["pos_embed"].shape == (1, 37*37, 384)
    weights["pos_embed"] = resample_abs_pos_embed(weights["pos_embed"], (16, 32), num_prefix_tokens=0)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False).cuda()
    cfg = model.pretrained_cfg
    print(timm.__version__, ARCH, len(weights), cfg["mean"], cfg["std"], flush=True)
    return model, [torch.tensor(cfg[k],device="cuda").view(1,3,1,1) for k in ("mean","std")]


def time_pairs(z):
    # (batch, 4 history frames, 4 cameras, 512 patches, channels)
    assert z.ndim == 5 and z.shape[1:4] == (4,4,512)
    n, c = len(z), z.shape[-1]
    return z.reshape(n,2,2,4,16,32,c).mean(2).transpose(1,2).contiguous()


@torch.inference_mode()
def encode(model, norm, batch):
    x = torch.from_numpy(np.stack(batch)).cuda()
    n = len(x)
    assert x.shape == (n,4,4,256,512,3) and x.dtype == torch.uint8
    x = x.reshape(n*16,256,512,3).permute(0,3,1,2).float().div_(255.)
    x = torch.nn.functional.interpolate(x, size=(224,448),mode="bilinear",align_corners=False,antialias=True)
    z = model.forward_features((x-norm[0])/norm[1])[:,5:]
    assert z.shape == (n*16,512,384)
    return time_pairs(z.reshape(n,4,4,512,384))


def project(x):
    x = x.reshape(-1,384)
    mean = x.mean(0,dtype=np.float64).astype(np.float32)
    x -= mean
    eig,vec = np.linalg.eigh((x.T@x/(len(x)-1)).astype(np.float64))
    basis = vec[:,-64:][:,::-1].copy()
    basis *= np.sign(basis[np.abs(basis).argmax(0),np.arange(64)])
    basis = basis.astype(np.float32)
    y = x@basis
    std = y.std(0,dtype=np.float64,ddof=1).astype(np.float32)
    cap = np.maximum(5.*std,np.quantile(np.abs(y),.9999,axis=0)).astype(np.float32)
    assert np.isfinite(cap).all() and (std>0).all()
    np.testing.assert_allclose(basis.T@basis,np.eye(64),atol=1.e-5)
    return dict(mean=mean,basis=basis,center=mean@basis,std=std,scale=cap/127.),float(eig[-64:].sum()/eig.sum())


@torch.inference_mode()
def main(smoke):
    start = time.monotonic()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    model, norm = network()
    tokens,_,fit,_,source,images = wa.frozen_inputs()
    prior = read(wa.OUT/"context.json")
    assert sha(wa.OUT/"context.npz") == prior["meta"]
    with np.load(wa.OUT/"context.npz",allow_pickle=False) as z:
        assert tokens == z["token"].tolist() and fit == z["fit_index"].tolist()
    batch = 3
    def chunks(ids):
        with ThreadPoolExecutor(5) as pool:
            jobs = {}
            for i in range(0,len(ids),batch):
                for j in range(i,min(i+batch*4,len(ids))):
                    if j not in jobs:
                        jobs[j] = pool.submit(images,tokens[ids[j]])
                sel = ids[i:i+batch]
                yield sel,encode(model,norm,[jobs.pop(j).result() for j in range(i,i+len(sel))])
    ids = fit[:batch]
    _,probe = next(chunks(ids))
    assert probe.shape == (batch,4,2,16,32,384) and torch.isfinite(probe).all()
    print("probe",probe.shape,probe.std().item(),round(time.monotonic()-start,2),flush=True)
    if smoke:
        return
    OUT.mkdir(parents=True,exist_ok=True)
    LARGE.mkdir(parents=True,exist_ok=True)
    path = LARGE/"context.npy"
    if (OUT/"context.json").exists() or path.exists():
        raise FileExistsError("Existing encoder cache, do not overwrite")
    rng = np.random.default_rng(wa.SEED)
    sample = np.empty((len(fit),8,64,384),np.float32)
    for step,(ii,z) in enumerate(chunks(fit)):
        ix = torch.tensor(np.array([[rng.choice(512,64,replace=False) for _ in range(8)] for j in ii]),device="cuda")
        sample[step*batch:step*batch+len(ii)] = z.view(len(ii),8,512,384).gather(2,ix[...,None].expand(-1,-1,-1,384)).cpu().numpy()
        if step%20 == 0:
            print("fit patches",step*batch+len(ii),round(time.monotonic()-start,2),flush=True)
    stats,retained = project(sample)
    print("PCA", retained,flush=True)
    write(OUT/"context.npz",token=np.array(tokens),fit_index=np.array(fit),**stats)
    gpu = {k:torch.from_numpy(v).cuda() for k,v in stats.items()}
    pooled = np.empty((len(tokens),4,2,384),np.float32)
    pending = path.with_suffix(".part")
    data = np.lib.format.open_memmap(pending,mode="w+",dtype=np.int8,shape=wa.SHAPE)
    mse,clip,seen = [],0,0
    for ii,z in chunks(list(range(len(tokens)))):
        pooled[ii] = z.mean((3,4)).cpu().numpy()
        p = (z-gpu["mean"])@gpu["basis"]
        q = p/gpu["scale"]
        v = q.round().clamp(-127,127)
        mse.extend(((v*gpu["scale"]-p)/gpu["std"]).square().flatten(1).mean(1).cpu().tolist())
        clip += int((q.abs()>127).sum())
        data[ii] = v.to(torch.int8).cpu().numpy()
        seen += len(ii)
        if seen%150 == 0 or seen == len(tokens):
            print("encoded",seen,round(time.monotonic()-start,2),flush=True)
    assert np.isfinite(pooled).all() and np.isfinite(mse).all() and seen == len(tokens)
    data.flush()
    del data
    pending.replace(path)
    write(OUT/"pooled.npz",token=np.array(tokens),x=pooled)
    save(OUT/"context.json",dict(path=str(path),data=digest(path),meta=sha(OUT/"context.npz"),
        pooled=sha(OUT/"pooled.npz"),source=source,code=sha(Path(__file__)),torch=str(torch.__version__),
        timm="1.0.22",encoder=ARCH,checkpoint=WEIGHT_SHA,shape=wa.SHAPE,fit=len(fit),variance=retained,
        mean=norm[0].flatten().tolist(),std=norm[1].flatten().tolist(),clip_fraction=float(clip/np.prod(wa.SHAPE)),
        rmse=float(np.sqrt(np.mean(mse))),seconds=time.monotonic()-start))
    print("finished",round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    with threadpool_limits(limits=2,user_api="blas"):
        main(cli.parse_args().smoke)
