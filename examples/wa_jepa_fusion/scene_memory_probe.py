"""Check remaining predictive memory on longer same-drive clips selected by index alone."""
import argparse
import json
import shutil
import tarfile
from pathlib import PurePosixPath

import numpy as np

from scene_innovation import InnovationFilter
from scene_innovation_trial import DEST, panel, read, record, sealed
from scene_io import OUT, digest, encode_context, file_for, log_frames, native, picture, setup, torch
from scene_reality import RECEIPTS
from scene_state import contiguous, observe_file

EXT = DEST/"long-clips"
LENGTH = 9


def clips():
    """Take nine consecutive indices starting at each original train/final block's first index."""
    result = []
    previous = None
    for r in panel():
        if r["role"] not in ("train","final"):
            continue
        if previous is None or r["log"]!=previous["log"] or r["index"]!=previous["index"]+1:
            frames = log_frames(r["log"])
            seq = []
            for i in range(r["index"],r["index"]+LENGTH):
                f = frames[i]
                seq.append(dict(r,index=i,token=f["token"],timestamp=f["timestamp"],cmd=int(np.argmax(f["driving_command"]))))
            result.append(seq)
        previous = r
    tokens = [r["token"] for seq in result for r in seq]
    if len(set(tokens))!=len(tokens):
        raise ValueError("Overlapping extension blocks")
    return result


def image_path(rel):
    for root in (OUT/"data/images",RECEIPTS,EXT/"images"):
        path = root/rel
        if path.exists():
            return path
    return EXT/"images"/rel


def prepare():
    blocks = clips()
    EXT.mkdir(parents=True,exist_ok=True)
    record(EXT/"manifest.json", {"length":LENGTH,"blocks":[[r["token"] for r in seq] for seq in blocks],
                                 "protocol":"start at original train/final block; reset on navigation change or frame gap"})
    requests = {}
    for seq in blocks:
        for r in seq:
            if file_for(r).exists():
                continue
            hist = log_frames(r["log"])[r["index"]-3:r["index"]+1]
            split = "trainval" if r["role"]=="train" else "test"
            wanted = requests.setdefault((split,r["shard"]),set())
            wanted.update(f["cams"][c]["data_path"] for f in hist for c in native.CAMS)
    for (split, shard), paths in requests.items():
        missing = {p for p in paths if not image_path(p).is_file()}
        if not missing:
            continue
        with tarfile.open(OUT/"archives"/f"openscene_sensor_{split}_camera_{shard}.tgz","r|gz") as tar:
            for item in tar:
                parts = PurePosixPath(item.name).parts
                rel = "/".join(parts[3:])
                if parts[:3]!=("openscene-v1.1","sensor_blobs",split) or rel not in missing or not item.isfile():
                    continue
                dest = EXT/"images"/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp = dest.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    shutil.copyfileobj(tar.extractfile(item),stream)
                tmp.replace(dest)
                missing.remove(rel)
                if not missing:
                    break
        if missing:
            raise ValueError(f"Missing {len(missing)} camera files in {shard}")
    print("Prepared",len(blocks),"nine-frame blocks",flush=True)


def obs_path(r):
    original = file_for(r)
    return original if original.is_file() else EXT/"observations"/(r["token"]+".npz")


@torch.inference_mode()
def encode():
    blocks = clips()
    net, _ = setup()
    native.picture = lambda rel: picture(image_path(rel))
    (EXT/"observations").mkdir(parents=True,exist_ok=True)
    for seq in blocks:
        for r in seq:
            dest = obs_path(r)
            if dest.exists():
                continue
            hist = log_frames(r["log"])[r["index"]-3:r["index"]+1]
            features = native.features(hist)
            temp = dest.with_suffix(".pending")
            with temp.open("wb") as stream:
                np.savez(stream,scene=encode_context(net,features),history=features["history_trajectory"][0].cpu().numpy(),
                         dynamics=features["ego_status"][0,4:].cpu().numpy())
            temp.replace(dest)
    print("All longer histories encoded",flush=True)


def examples(blocks,model):
    zero = InnovationFilter(model.base,np.zeros_like(model.feedback))
    for seq in blocks:
        previous = None
        for r in seq:
            observation = observe_file(obs_path(r))
            if contiguous(previous,r):
                if count>=3:
                    predictors = (belief.mean.diff(model.base.center),belief.innovation,older)
                    yield r,predictors,observation.diff(model.base.center),zero.forecast_mean(control,1),model.forecast_mean(belief,1)
                older = belief.innovation
                belief = model.observe(belief,observation)
                control = zero.observe(control,observation)
                count += 1
            else:
                belief, control, count = model.start(observation),zero.start(observation),1
            previous = r


def probe():
    model, _ = sealed()
    blocks = clips()
    train = [s for s in blocks if s[0]["role"]=="train"]
    test = [s for s in blocks if s[0]["role"]=="final"]
    gram = np.zeros((len(model.feedback),3,3))
    rhs = np.zeros((len(model.feedback),3))
    targets = []
    for row, xs, y, _, _ in examples(train,model):
        for i,x in enumerate(xs):
            rhs[:,i] += x.products(y)
            for j in range(i+1):
                gram[:,i,j] += x.products(xs[j])
                gram[:,j,i] = gram[:,i,j]
        targets.append(row["token"])
    for i in range(3):
        gram[:,i,i] += np.maximum(.01*gram[:,i,i],1e-9)
    coefficients = [np.linalg.solve(gram[:,:k,:k],rhs[:,:k,None])[:,:,0] for k in (2,3)]
    record(EXT/"probe-model.json",dict(version=digest(DEST/"version.json"),fit_targets=targets,
           input_order=["posterior mean","current innovation","preceding innovation"],
           coefficients=[c.tolist() for c in coefficients],ridge="1% diagonal training second moment"))
    errors = []
    for row, xs, y, control, augmented in examples(test,model):
        preds = [control.scene-model.base.center.scene,augmented.scene-model.base.center.scene]
        for coef in coefficients:
            preds.append(sum(coef[:4,i,None,None,None,None]*x.scene for i,x in enumerate(xs[:coef.shape[1]])))
        errors.append(dict(token=row["token"],drive=row["physical"],mse=[float(np.mean((y.scene-p)**2)) for p in preds]))
    mse = np.array([r["mse"] for r in errors])
    drives = sorted({r["drive"] for r in errors})
    by_drive = {drive:np.sqrt(np.mean([r["mse"] for r in errors if r["drive"]==drive],axis=0)).tolist() for drive in drives}
    result = dict(train_targets=len(targets),final_targets=len(errors),drives=len(drives),per_drive=by_drive,
                  order=["original filter","innovation filter","probe current augmented state","probe plus preceding innovation"],
                  rmse=np.sqrt(mse.mean(axis=0)).tolist(),window_wins=[int((mse[:,i+1]<mse[:,i]).sum()) for i in (0,2)],
                  per_window=errors,probe_sha256=digest(EXT/"probe-model.json"))
    record(EXT/"results.json",result)
    print(result["train_targets"],result["final_targets"],result["rmse"],result["window_wins"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","encode","probe"))
    {"prepare":prepare,"encode":encode,"probe":probe}[parser.parse_args().phase]()
