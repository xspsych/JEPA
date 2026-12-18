"""Prepare matched, development-only traffic clips from the previously mined episodes."""
import argparse
import shutil
import tarfile
from pathlib import PurePosixPath

import numpy as np

from scene_innovation_trial import DEST as PRIOR, panel, read, record
from scene_io import OUT, encode_context, log_frames, native, picture, setup, torch
from scene_memory_probe import image_path, obs_path
from scene_state import contiguous
from scene_traffic_events import EVENTS, events

DEST = OUT/"scene-two-innovation-v1"
CASE_DIR = DEST/"traffic"


def sample_rows(r, end):
    frames = log_frames(r["log"])
    seq = [dict(r,index=i,token=frames[i]["token"],timestamp=frames[i]["timestamp"],
                cmd=int(np.argmax(frames[i]["driving_command"]))) for i in range(end-5,end+1)]
    return seq if all(contiguous(a,b) for a,b in zip(seq,seq[1:])) else []


def choose():
    rows = {r["log"]:r for r in panel() if r["role"]=="train"}
    inventory = read(PRIOR/"training_event_inventory.json")["events"]
    result = []
    excluded = []
    for log,r in sorted(rows.items()):
        frames = log_frames(log)
        candidates = [(name,v) for name in EVENTS for v in inventory[name]["episodes"] if v["log"]==log]
        positives = {i for _,v in candidates for i in range(v["start"],v["end"]+1)}
        controls = set()
        for name,episode in candidates:
            i = episode["start"]
            if i<8 or not sample_rows(r,i):
                excluded.append([name,log,i,"insufficient continuous same-command prehistory"])
                continue
            speed = lambda k: float(np.linalg.norm(frames[k]["ego_dynamic_state"][:2]))
            choices = []
            for j in range(8,len(frames)-1):
                if any(k in positives or k in controls for k in range(j-7,j+3)):
                    continue
                if np.argmax(frames[j]["driving_command"])!=np.argmax(frames[i]["driving_command"]):
                    continue
                if not sample_rows(r,j):
                    continue
                known = events(frames[j-1], frames[j])
                if all(v is not None and not v for v in known):
                    choices.append(j)
            if not choices:
                excluded.append([name,log,i,"no matched control"])
                continue
            j = min(choices,key=lambda c:(abs(speed(c-1)-speed(i-1)),abs(c-i),c))
            controls.update(range(j-5,j+1))
            result.append(dict(event=name,log=log,drive=r["physical"],case=i,control=j,
                               pre_speed_gap_mps=abs(speed(j-1)-speed(i-1))))
    return dict(pairs=result,excluded=excluded)


def groups():
    rows = {r["log"]:r for r in panel() if r["role"]=="train"}
    for pair in read(CASE_DIR/"pairs.json")["pairs"]:
        for arm in ("case","control"):
            yield pair,arm,sample_rows(rows[pair["log"]],pair[arm])


def cached_image(rel):
    old = image_path(rel)
    return old if old.is_file() else CASE_DIR/"images"/rel


def cached_obs(r):
    old = obs_path(r)
    return old if old.is_file() else CASE_DIR/"observations"/(r["token"]+".npz")


def extract_images(wanted, split, locate, destination):
    """Read requested relative camera paths once per immutable local dataset shard."""
    for shard,paths in wanted.items():
        missing = {p for p in paths if not locate(p).is_file()}
        if not missing:
            continue
        with tarfile.open(OUT/"archives"/f"openscene_sensor_{split}_camera_{shard}.tgz","r|gz") as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts
                rel = "/".join(parts[3:])
                if parts[:3]!=("openscene-v1.1","sensor_blobs",split) or rel not in missing or not member.isfile():
                    continue
                dest = destination/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp = dest.with_suffix(".pending")
                with tmp.open("wb") as stream:
                    shutil.copyfileobj(tar.extractfile(member),stream)
                tmp.replace(dest)
                missing.remove(rel)
                if not missing:
                    break
        if missing:
            raise ValueError(f"Missing {len(missing)} images from {shard}")


def prepare():
    CASE_DIR.mkdir(parents=True,exist_ok=True)
    record(CASE_DIR/"pairs.json",choose())
    wanted = {}
    for _,_,seq in groups():
        for r in seq:
            if cached_obs(r).exists():
                continue
            frames = log_frames(r["log"])[r["index"]-3:r["index"]+1]
            wanted.setdefault(r["shard"],set()).update(f["cams"][c]["data_path"] for f in frames for c in native.CAMS)
    extract_images(wanted,"trainval",cached_image,CASE_DIR/"images")
    print("Prepared traffic episodes and matched controls",flush=True)


@torch.inference_mode()
def encode():
    net,_ = setup()
    native.picture = lambda rel: picture(cached_image(rel))
    (CASE_DIR/"observations").mkdir(exist_ok=True)
    for _,_,seq in groups():
        for r in seq:
            dest = cached_obs(r)
            if dest.exists():
                continue
            features = native.features(log_frames(r["log"])[r["index"]-3:r["index"]+1])
            temp = dest.with_suffix(".pending")
            with temp.open("wb") as stream:
                np.savez(stream,scene=encode_context(net,features),history=features["history_trajectory"][0].cpu().numpy(),
                         dynamics=features["ego_status"][0,4:].cpu().numpy())
            temp.replace(dest)
    print("Traffic observations encoded",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","encode"))
    {"prepare":prepare,"encode":encode}[parser.parse_args().phase]()
