"""Inventory four-frame sensor paths. Audit tar headers in memory without extracting payloads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/"outputs/wa-jepa-fusion"
HARD=LAB/"navhard-local-v1"
OUT=LAB/"gsroad-v1"
BASE=LAB.parent/"wa-jepa-official"
sys.path[:0]=[str(BASE/x) for x in ("nuplan-v1.2","navsim-v2.2","score-deps","runtime")]
CAMS=("CAM_F0","CAM_L0","CAM_R0","CAM_B0","CAM_L1","CAM_R1","CAM_L2","CAM_R2")
SENSORS=(*CAMS,"LIDAR")
SPLITS={"fit":791,"cal":175,"test":183,"hard1":68,"hard2":776}


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def relative(file):
    return file.relative_to(ROOT).as_posix()


class SceneReader(pickle.Unpickler):
    def find_class(self,module,name):
        if os.name=="nt" and (module,name)==("pathlib","PosixPath"):
            return PurePosixPath
        return super().find_class(module,name)


@lru_cache(2)
def load(file):
    with file.open("rb") as f:
        return SceneReader(f).load()


def records():
    source=LAB/"value70-v3/roster.json"
    roster=read(OUT/"roster.json")
    assert roster["source"]==sha(source)
    train=read(source)["samples"]
    assert roster["rows"]==[{k:r[k] for k in ("token","split","drive")} for r in train]
    for r in train:
        yield r["token"],r["split"],Path(r["file"]),r["i"],None
    orig=read(HARD/"original-image-manifest.json")
    panels=[LAB/"failure70-v1"/f for f in ("issued.json","panel/issued.json")]
    hard={t:r["stage"] for f in panels for t,r in read(f)["rows"].items() if r["panel"]=="hard"}
    syn={j["token"]:j["source"] for f in (HARD/"stage2-cache-sources").glob("*.json")
         for j in (read(f),) if j["token"] in hard}
    for token,stage in hard.items():
        if stage==1:
            yield token,"hard2",HARD/"data/synthetic-scenes"/syn[token],None,None
        else:
            name=orig[token]["log"]
            file=next(j/(name+".pkl") for j in (HARD/"data/logs",LAB/"data/logs",BASE/"data/logs")
                      if (j/(name+".pkl")).is_file())
            i=next(i for i,r in enumerate(load(file)) if r["token"]==token)
            yield token,"hard1",file,i,int(orig[token]["shard"])


def names(h):
    c=h.get("camera_dict",h.get("cams",{}))
    d={k.upper():str(v["data_path"]) for k,v in c.items() if v.get("data_path")}
    d["LIDAR"]=str(h.get("lidar_path") or "")
    assert set(d)==set(SENSORS)
    for key,p in d.items():
        f=PurePosixPath(p)
        assert not f.is_absolute() and ".." not in f.parts and len(f.parts)==3
        assert f.parts[1]==("MergedPointCloud" if key=="LIDAR" else key)
    return d


def packets():
    rows=defaultdict(dict)
    shards=Counter()
    for token,split,file,i,shard in records():
        seq=load(file)
        hist=seq["frames"][:4] if i is None else seq[i-3:i+1]
        assert len(hist)==4 and hist[-1]["token"]==token
        assert all(a["timestamp"]<b["timestamp"] for a,b in zip(hist,hist[1:]))
        rows[split][token]=[names(h) for h in hist]
        if shard is not None:
            shards[shard]+=1
    assert {k:len(v) for k,v in rows.items()}==SPLITS
    return rows,shards


def archives(shards):
    train=read(LAB/"raw-signal-census-v1/cohort.json")["archive_hashes"]
    test=read(HARD/"original-all-archives.json")
    for name in ("hist","curr"):
        f=HARD/"archives"/f"navsim_v2.2_navhard_two_stage_{name}_sensors.tar.gz"
        yield f,"hard2",read(HARD/(name+"_sensors-bytes.json"))["sha256"]
    for j in sorted(shards):
        m=test[str(j)]
        yield ROOT/m["path"],"hard1",m["sha256"]
    for j,digest in train.items():
        yield LAB/"archives"/f"openscene_sensor_trainval_camera_{j}.tgz","train",digest


def loose(targets):
    # Restrict the search to the project's known input and sensor roots.
    roots=list(dict.fromkeys([LAB/"data/images",LAB/"navtrain-camera-road-v1/train-images",
        BASE/"data/images",HARD/"data/original-sensors",HARD/"data/synthetic-sensors",
        *sorted(LAB.glob("*/images")),*sorted(LAB.glob("*/*/images"))]))
    stored=set()
    folders={}
    for root in roots:
        if not root.is_dir():
            continue
        found=0
        for log in root.iterdir():
            if not log.is_dir():
                continue
            for cam in log.iterdir():
                if not cam.is_dir() or cam.name not in (*CAMS,"MergedPointCloud"):
                    continue
                for f in cam.iterdir():
                    p="/".join((log.name,cam.name,f.name))
                    if p in targets and f.is_file() and f.stat().st_size>0:
                        stored.add(p)
                        found+=1
        if found:
            folders[relative(root)]=found
    return stored,folders


def summary(rows,available):
    count={}
    for split,windows in rows.items():
        columns={}
        for k in SENSORS:
            paths={d[k] for history in windows.values() for d in history}
            columns[k]=dict(paths=len(paths),present=len(paths & available),
                four_frames=sum(all(d[k] in available for d in history) for history in windows.values()))
        complete={str(n):sum(all(d[k] in available for d in history for k in CAMS[:n])
                             for history in windows.values()) for n in (4,8)}
        count[split]=dict(windows=len(windows),sensors=columns,complete_camera_windows=complete)
    return count


def scan(targets,sources,workers):
    def files(item):
        f,kind,_=item
        allowed=targets[kind]
        found=set()
        with tarfile.open(f,"r:gz") as tar:
            for member in tar:
                if member.isfile() and member.size>0:
                    p="/".join(member.name.split("/")[-3:])
                    if p in allowed:
                        found.add(p)
                tar.members.clear()
        print(f.name,len(found),flush=True)
        return found
    found=set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(files,sources):
            found.update(part)
    return found


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--quick",action="store_true",help="Recheck metadata and loose files only")
    args=cli.parse_args()
    rows,shards=packets()
    sources=list(archives(shards))
    targets=defaultdict(set)
    for split,windows in rows.items():
        key=split if split.startswith("hard") else "train"
        for hist in windows.values():
            for frame in hist:
                targets[key].update(frame.values())
    all_paths=set.union(*targets.values())
    loose_files,roots=loose(all_paths)
    refs=[OUT/"roster.json",LAB/"value70-v3/roster.json",LAB/"failure70-v1/issued.json",
          LAB/"failure70-v1/panel/issued.json",LAB/"raw-signal-census-v1/cohort.json",
          HARD/"original-image-manifest.json",HARD/"original-all-archives.json",
          HARD/"hist_sensors-bytes.json",HARD/"curr_sensors-bytes.json"]
    report=dict(source=sha(Path(__file__)),refs={relative(k):sha(k) for k in refs},
        scope="Four ordered history frames through each cutoff. Sensor file presence, not image decoding or quality.",
        camera_order=list(CAMS),first_stage_shards={str(k):shards[k] for k in sorted(shards)},
        archive_note="SHA256 recorded by prior archive manifests. Member checks require a nonempty regular file matching the final three path components. No payload is extracted.",
        archive_files={relative(f):dict(group=kind,bytes=f.stat().st_size,prior_digest=d) for f,kind,d in sources},
        paths_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        selected_file_roots=roots,loose=summary(rows,loose_files),
        samples={k:dict(token=next(iter(v)),latest=next(iter(v.values()))[-1]) for k,v in rows.items()})
    dst=OUT/"sensors.json"
    if args.quick:
        saved=read(dst)
        assert report=={k:saved[k] for k in report}
        print("metadata and loose files verified",sha(dst))
        return
    stored=scan(targets,sources,args.workers)
    report["archives"]=summary(rows,stored)
    report["combined"]=summary(rows,stored|loose_files)
    for group,info in report["combined"].items():
        print(group,info["complete_camera_windows"],info["sensors"]["LIDAR"])
    if dst.exists():
        assert report==read(dst)
    else:
        with dst.open("x",encoding="utf-8") as f:
            json.dump(report,f,ensure_ascii=False,indent=2)
            f.write("\n")
    print("all sensors verified",sha(dst))


if __name__=="__main__":
    main()
