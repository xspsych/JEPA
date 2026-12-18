"""Generate frozen native joint samples using only the available history."""
import argparse
from contextlib import nullcontext
from functools import lru_cache
import json
import os
import pickle
import sys
from time import perf_counter
from unittest.mock import patch
from panel import BASE, OUT
sys.path.insert(0,str(BASE))
import run_navtest as native
from run_navtest import torch, np, cv2, Image

SEEDS=(1,2,3,4)

@lru_cache(maxsize=80)
def picture(file):
    with Image.open(OUT/"data/images"/file) as im:
        rgb=cv2.resize(np.asarray(im),(512,256),interpolation=cv2.INTER_AREA)
    return torch.from_numpy(rgb).permute(2,0,1).float().div_(255).mul_(2).sub_(1).clamp_(-1,1)

def describe(out):
    scene=out["pred_scene"][0].float()
    context=out["context_scene"][0].float()
    # Pool with fixed, non-trained bins; average over tokens, preserving grouped channel contrasts.
    def pool(x):
        return x.mean(0).reshape(12 if x.shape[-1]%12==0 else 8,-1).mean(1)
    per_time=scene.reshape(out["future_steps"],-1,scene.shape[-1])
    change=(per_time[-1]-per_time[0]).square().mean().sqrt().reshape(1)
    return torch.cat([pool(context),pool(scene),pool(per_time[-1]-per_time[0]),change]).cpu().numpy()

def generate(smoke=False,group=None):
    torch.set_num_threads(4)
    # Use the TF32 flag in the official EPDMS preset for both trial arms.
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    net,info=native.load_model()
    if smoke:
        saved=json.loads((BASE/"predictions.json").read_text())["rows"][0]
        folder=BASE/"data/logs"
        log=saved["log"]
        frames=pickle.loads((folder/(log+".pkl")).read_bytes())
        rows=[dict(log=log,index=next(i for i,f in enumerate(frames) if f["token"]==saved["token"]),token=saved["token"])]
    else:
        rows=json.loads((OUT/(f"panel-{group}.json" if group else "panel.json")).read_text())
        folder=OUT/"data/logs"
        native.picture=picture
    outdir=OUT/("smoke" if smoke else "joint")
    outdir.mkdir(parents=True,exist_ok=True)
    current=None
    with torch.inference_mode():
        for count,row in enumerate(rows,1):
            dest=outdir/(row["token"]+".npz")
            if dest.exists() and not smoke:
                continue
            if row["log"]!=current:
                current=row["log"]
                frames=pickle.loads((folder/(current+".pkl")).read_bytes())
            i=row["index"]
            h=frames[i-3:i+1]
            torch.cuda.synchronize()
            start=perf_counter()
            feat=native.features(h)
            context=None
            paths=[]
            scene_features=[]
            seconds=[]
            for seed in SEEDS:
                begin=perf_counter()
                net.flow_inference_seed=seed
                # This tensor belongs to this history only. Branch noise is independently seeded.
                cached = nullcontext() if context is None else patch.object(net,"_encode_scene_context",return_value=context)
                with cached:
                    out=net.predict_future_scene_for_visualization(feat,include_teacher=False)
                context=out["context_scene"]
                paths.append(out["pred_traj"][0].float().cpu().numpy())
                scene_features.append(describe(out))
                seconds.append(perf_counter()-begin)
            elapsed=perf_counter()-start
            if smoke:
                net.flow_inference_seed=1
                assert np.max(np.abs(paths[0]-net.predict_trajectory(feat)[0].float().cpu().numpy()))<1e-5
                print("Old numeric-mode max absolute change",np.max(np.abs(paths[0]-np.asarray(saved["pred"]))),flush=True)
                net.flow_inference_seed=SEEDS[-1]
                assert np.max(np.abs(paths[-1]-net.predict_trajectory(feat)[0].float().cpu().numpy()))<1e-5
            tmp=dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f,paths=paths,latent=scene_features,status=h[-1]["ego_dynamic_state"],cmd=np.argmax(h[-1]["driving_command"]),
                         ego=native.poses(h)[-1],seeds=SEEDS,elapsed=elapsed,branch_seconds=seconds)
            os.replace(tmp,dest)
            if count==1 or count%10==0 or count==len(rows):
                print("Joint samples",count,len(rows),current,round(elapsed,3),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--group")
    args=parser.parse_args()
    import msvcrt
    from time import sleep
    with (OUT/"gpu.lock").open("a+b") as lock:
        while True:
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                sleep(2)
        generate(args.smoke,args.group)
