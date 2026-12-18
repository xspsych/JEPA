"""Train the second innovation, seal full-state laws, and score matched camera futures."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from scene_innovation_trial import DEST as PRIOR, occupancy_head, panel, read, record, sealed
from scene_io import digest, encode_context, log_frames, native, picture, setup
from scene_memory_probe import clips, image_path, obs_path
from scene_reality import target_hist
from scene_replay import H, TASK_STEPS
from scene_state import camera_basis, contiguous, observe_file, vehicle_events
from scene_two_innovations import TwoLagFilter
from scene_two_lag_cases import DEST


def segments(rows):
    seq = []
    for r in rows:
        if seq and not contiguous(seq[-1],r):
            yield seq
            seq = []
        seq.append(r)
    if seq:
        yield seq


def streams():
    short = [r for r in panel() if r["role"]!="train"]
    for seq in segments(short):
        yield seq[0]["cohort"],seq
    for block in clips():
        if block[0]["role"]=="final":
            for seq in segments(block):
                yield "long",seq


def tensor_hash(arrays):
    signature = hashlib.sha256()
    for a in arrays:
        signature.update(np.ascontiguousarray(a).view(np.uint8))
    return signature.hexdigest()


def state_hash(b):
    return tensor_hash([b.mean.scene,b.mean.drive,b.innovation.scene,b.innovation.drive,
                        b.previous.scene,b.previous.drive,b.variance])


def condition_chain(models, seq):
    bs = []
    for i,r in enumerate(seq):
        y = observe_file(obs_path(r))
        bs = [m.start(y) for m in models] if i==0 else [m.observe(b,y) for m,b in zip(models,bs)]
        yield r,bs


def gaussian_terms(errors, loadings):
    """Per registered camera basis: log determinant and squared Mahalanobis error."""
    h,groups = errors.shape[:2]
    res = errors.reshape(h,groups,-1).transpose(1,0,2)
    gram = res @ res.swapaxes(-1,-2) / res.shape[-1]
    cov = loadings @ loadings.swapaxes(-1,-2)
    signs,det = np.linalg.slogdet(cov)
    if np.any(signs<=0):
        raise ValueError("Singular observation law")
    return det, np.trace(np.linalg.solve(cov,gram),axis1=-2,axis2=-1)


def fit():
    parent,_ = sealed()
    one = TwoLagFilter(parent.base,parent.feedback,np.zeros_like(parent.feedback))
    train = [seq for block in clips() if block[0]["role"]=="train" for seq in segments(block)]
    xx = np.zeros_like(parent.feedback)
    xy = xx.copy()
    targets = []
    for seq in train:
        for i,(r,(b,)) in enumerate(condition_chain([one],seq)):
            if i>=2 and i+1<len(seq):
                y = observe_file(obs_path(seq[i+1]))
                error = y.diff(one.forecast_mean(b,1))
                xx += b.previous.products(b.previous)
                xy += b.previous.products(error)
                targets.append(seq[i+1]["token"])
    if not targets:
        raise ValueError("No matured second-lag training targets")
    two = TwoLagFilter(parent.base,parent.feedback,xy/(xx+np.maximum(.01*xx,1e-9)))
    sums = np.zeros((2,4))
    count = 0
    for seq in train:
        truths = [observe_file(obs_path(r)).scene for r in seq]
        for i,(r,bs) in enumerate(condition_chain((one,two),seq)):
            hs = [h for h in TASK_STEPS if i+h<len(seq)]
            if not hs:
                continue
            for arm,(model,b) in enumerate(zip((one,two),bs)):
                errors = np.stack([truths[i+h]-model.forecast_mean(b,h).scene for h in hs])
                noise = model.joint(b.variance,max(hs))[2]
                _,quad = gaussian_terms(errors,noise[np.array(hs)-1,:4].transpose(1,0,2))
                sums[arm] += quad
            count += len(hs)
    scales = sums/count
    if np.any(scales<=0) or not np.isfinite(scales).all():
        raise ValueError("Invalid fitted camera variance scale")
    DEST.mkdir(exist_ok=True)
    record(DEST/"version.json",dict(parent=digest(PRIOR/"version.json"),model_source=digest(Path(__file__).with_name("scene_two_innovations.py")),
           second_feedback=two.second.tolist(),fit_targets=targets,scale_fit_target_times=count,
           camera_variance_scales=scales.tolist(),model_order=["one","two"],train_drives=sorted({r["physical"] for s in train for r in s}),
           protocol="Second coefficient fit to actual one-lag residuals, b1 fixed. Separate train-only joint Gaussian variance MLE for each model and camera basis. No scale changes for driving.",
           primary="warmed-up next-frame RMSE, 2s and 4s original-panel real RMSE, nominal 90% coverage, joint NLL."))
    print("Training frozen",len(targets),count,scales.tolist(),flush=True)


def models():
    parent,_ = sealed()
    version = read(DEST/"version.json")
    if version["parent"]!=digest(PRIOR/"version.json") or version["model_source"]!=digest(Path(__file__).with_name("scene_two_innovations.py")):
        raise ValueError("Frozen model identity mismatch")
    return (TwoLagFilter(parent.base,parent.feedback,np.zeros_like(parent.feedback)),
            TwoLagFilter(parent.base,parent.feedback,np.asarray(version["second_feedback"])))


def issue():
    ms = models()
    entries = []
    for stream,seq in streams():
        for i,(r,bs) in enumerate(condition_chain(ms,seq)):
            entries.append(dict(stream=stream,token=r["token"],drive=r["physical"],cmd=r["cmd"],cutoff=r["timestamp"],
                                root=seq[0]["token"],depth=i,observation_sha256=digest(obs_path(r)),
                                states=[state_hash(b) for b in bs]))
    record(DEST/"publications.json",dict(version=digest(DEST/"version.json"),entries=entries))
    print("Sealed",len(entries),"paired posterior laws",flush=True)


def publications():
    signed = read(DEST/"publications.json")
    if signed["version"]!=digest(DEST/"version.json"):
        raise ValueError("Incompatible signed model")
    return {(e["stream"],e["token"]):e for e in signed["entries"]}


def checked_chain(ms,seq,stream,signed):
    for i,(row,bs) in enumerate(condition_chain(ms,seq)):
        p = signed[stream,row["token"]]
        if (p["states"]!=[state_hash(b) for b in bs] or p["depth"]!=i or p["root"]!=seq[0]["token"]
                or p["observation_sha256"]!=digest(obs_path(row)) or p["cutoff"]!=row["timestamp"]):
            raise ValueError("Replayed state differs from publication")
        yield row,bs


class CameraReceipts:
    def __init__(self, locate=image_path):
        self.net = None
        self.locate = locate

    def scene(self,row,h):
        hist = target_hist(row,h)
        path = obs_path({"token":hist[-1]["token"]})
        if path.exists():
            return observe_file(path).scene
        if self.net is None:
            self.net,_ = setup()
            native.picture = lambda rel: picture(self.locate(rel))
        return camera_basis(encode_context(self.net,native.features(hist)).astype(float))


def reality(holdout=False):
    ms = models()
    signed = publications()
    scales = np.asarray(read(DEST/"version.json")["camera_variance_scales"])
    head = occupancy_head()
    if holdout:
        from scene_two_lag_receipts import locate
        receipts = CameraReceipts(locate)
    else:
        receipts = CameraReceipts()
    details = []
    one_step = []
    for stream,seq in streams():
        if holdout and not stream.startswith("shadow"):
            continue
        for i,(r,bs) in enumerate(checked_chain(ms,seq,stream,signed)):
            if i+1<len(seq):
                y = observe_file(obs_path(seq[i+1])).scene
                one_step.append(dict(stream=stream,drive=r["physical"],depth=i,target=seq[i+1]["token"],
                                     mse=[float(np.mean((m.forecast_mean(b,1).scene-y)**2)) for m,b in zip(ms,bs)]))
            if not holdout and stream!="final":
                continue
            frames = log_frames(r["log"])
            hs = [h for h in TASK_STEPS if all(np.argmax(f["driving_command"])==r["cmd"]
                  for f in frames[r["index"]+1:r["index"]+h+1])]
            if not hs:
                continue
            truth = [receipts.scene(r,h) for h in hs]
            arms = {}
            for arm,(m,b) in enumerate(zip(ms,bs)):
                pred = [m.forecast_mean(b,h) for h in hs]
                errors = np.stack([v-p.scene for v,p in zip(truth,pred)])
                _,latent,noises = m.joint(b.variance,max(hs))
                L = noises[np.array(hs)-1,:4].transpose(1,0,2)
                det,quad = gaussian_terms(errors,L)
                for name,scale in (("raw",np.ones(4)),("cal",scales[arm])):
                    nll = .5*(np.log(2*np.pi)+np.mean(det/len(hs)+np.log(scale)+quad/(len(hs)*scale)))
                    var = (L**2).sum(axis=-1).T*scale
                    coverage = (np.abs(errors)<=1.6448536269514722*np.sqrt(var)[:,:,None,None,None,None]).mean(axis=(1,2,3,4,5))
                    brier = []
                    for h,p in zip(hs,pred):
                        latent_var = (latent[h,:,0]**2).sum(axis=-1)
                        latent_var[:4] *= scale
                        prob = head.probability(p.features(),latent_var)
                        brier.append(float(np.mean((prob-vehicle_events(frames[r["index"]+h]))**2)))
                    arms[("one","two")[arm]+"_"+name] = dict(nll=float(nll),coverage=coverage.tolist(),
                            mse=np.mean(errors**2,axis=(1,2,3,4,5)).tolist(),brier=brier)
            details.append(dict(token=r["token"],drive=r["physical"],depth=i,horizons=hs,arms=arms))
    summaries = {}
    for name in details[0]["arms"]:
        summ = {"joint_nll":float(np.average([d["arms"][name]["nll"] for d in details],weights=[len(d["horizons"]) for d in details]))}
        for h in TASK_STEPS:
            matches = [(d["arms"][name],d["horizons"].index(h)) for d in details if h in d["horizons"]]
            summ[str(h)] = dict(n=len(matches),rmse=float(np.sqrt(np.mean([a["mse"][j] for a,j in matches]))),
                                coverage90=float(np.mean([a["coverage"][j] for a,j in matches])),
                                brier=float(np.mean([a["brier"][j] for a,j in matches])))
        summaries[name] = summ
    warm = [r for r in one_step if r["stream"]=="long" and r["depth"]>=2]
    grouped = {d:np.sqrt(np.mean([r["mse"] for r in warm if r["drive"]==d],axis=0)).tolist() for d in sorted({r["drive"] for r in warm})}
    baseline = read(PRIOR/"probability.json")["arms"]["innovation"]["joint_nats_per_visual_coordinate_time"]
    if not holdout and abs(baseline-summaries["one_raw"]["joint_nll"])>1e-8:
        raise ValueError("One-lag control failed to reproduce the original joint score")
    warmed = dict(n=len(warm),rmse=np.sqrt(np.mean([r["mse"] for r in warm],axis=0)).tolist(),
                  wins=sum(r["mse"][1]<r["mse"][0] for r in warm),by_drive=grouped) if warm else None
    record(DEST/("shadow-reality.json" if holdout else "reality.json"),dict(publications=digest(DEST/"publications.json"),summary=summaries,
           warmed=warmed,
           details=details,one_step=one_step,real_tv_bound=None))
    print(summaries,grouped,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","issue","reality","shadow"))
    {"fit":fit,"issue":issue,"reality":reality,"shadow":lambda:reality(True)}[parser.parse_args().phase]()
