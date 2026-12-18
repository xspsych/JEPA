"""Register mature training windows and chronologically later, source-disjoint navtest windows."""
import csv
import json
import pickle
import tarfile
from pathlib import Path, PurePosixPath

from continual_inputs import CAMS, OUT, ROOTS, RUN, SCHEDULE, digest, save
from navhard_score import BASE, SPLITS, yaml
from panel import parent_id


DEST = OUT / "component-selector-v1"
MANIFEST = DEST / "cohort.json"
IMAGE_ROOTS = (*ROOTS, DEST/"images", BASE/"data/images", OUT/"navhard-local-v1/data/original-sensors")


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    schedule = read(SCHEDULE)["log_order"]
    frozen = read(RUN/"joint-r3/frozen-policy.json")
    samples = set(frozen["samples"]["dream"])
    samples.update(o["token"] for o in schedule[6]["origins"] if o["role"]=="gate_3")
    train, holdout = [], []
    for entry in schedule:
        source = OUT/"data/logs"/(entry["log"]+".pkl")
        if not any(o["token"] in samples for o in entry["origins"]):
            continue
        frames = pickle.loads(source.read_bytes())
        for o in entry["origins"]:
            if o["token"] in samples:
                train.append(dict(log=entry["log"],file=str(source),frame=o["frame"],token=o["token"],cutoff=o["cutoff_us"],mature=int(frames[o["frame"]+10]["timestamp"])))
    if {r["token"] for r in train}!=samples:
        raise ValueError("Missing registered training target")
    used = {r["token"] for r in read(OUT/"panel.json")}
    used.update(r["token"] for r in read(BASE/"predictions.json")["rows"])
    for path in (OUT/"navtest-qinmeng-v1").glob("*/paired.csv"):
        with path.open(encoding="utf-8-sig",newline="") as f:
            used.update(r["token"] for r in csv.DictReader(f))
    with (OUT/"navhard-local-v1/stage_one.jsonl").open(encoding="utf8") as f:
        used.update(json.loads(line)["token"] for line in f if line.strip())
    split_file = SPLITS/"scene_filter/navtest.yaml"
    split = yaml.load(split_file.read_bytes(),Loader=getattr(yaml,"CSafeLoader",yaml.SafeLoader))
    legal, logs = set(split["tokens"]),set(split["log_names"])
    idx = read(OUT/"archives/test_index.json")
    parents = {parent_id(e["log"]) for e in schedule}
    roots = [OUT/"data/logs",OUT/"navhard-local-v1/data/logs",OUT/"navtest-qinmeng-v1/sparse/logs",BASE/"data/logs"]
    required = {}
    for shard in (15,19,25,29):
        for log in sorted(idx["openscene_sensor_test_"+str(shard)]):
            if log not in logs or parent_id(log) in parents:
                continue
            path = next((r/(log+".pkl") for r in roots if (r/(log+".pkl")).is_file()),None)
            if path is None:
                continue
            frames = pickle.loads(path.read_bytes())
            if frames[0]["timestamp"] <= max(r["mature"] for r in train):
                continue
            for i in range(3,len(frames)-10):
                f = frames[i]
                if f["token"] not in legal or not f["roadblock_ids"]:
                    continue
                if any(v["token"] in used for v in frames[max(0,i-13):i+14]):
                    continue
                if any(not 400000 < frames[j+1]["timestamp"]-frames[j]["timestamp"] < 550000 for j in range(i-3,i+10)):
                    continue
                holdout.append(dict(log=log,file=str(path),frame=i,token=f["token"],cutoff=int(f["timestamp"])))
                required.setdefault(shard,set()).update(h["cams"][cam]["data_path"] for h in frames[i-3:i+1] for cam in CAMS)
    holdout.sort(key=lambda r:(r["cutoff"],r["token"]))
    if len(holdout)<32 or len({r["token"] for r in holdout})!=len(holdout) or samples.intersection(r["token"] for r in holdout):
        raise ValueError("Too few independent or unique evaluation origins")
    result=dict(train=train,holdout=holdout,known_scored_tokens_excluded=len(used),split_sha256=digest(split_file),
                metadata_sha256={str(p):digest(p) for p in {Path(r["file"]) for r in train+holdout}})
    if MANIFEST.exists() and read(MANIFEST)!=result:
        raise ValueError("Registered cohort changed")
    save(MANIFEST,result)
    print("Registered",len(train),"training and",len(holdout),"evaluation windows across",
          len({parent_id(r["log"]) for r in holdout}),"evaluation recordings",flush=True)
    for shard,paths in required.items():
        missing={p for p in paths if not any((r/p).is_file() for r in IMAGE_ROOTS)}
        if not missing:
            continue
        archive = OUT/"archives"/f"openscene_sensor_test_camera_{shard}.tgz"
        with tarfile.open(archive,"r|gz") as tar:
            for member in tar:
                parts=PurePosixPath(member.name).parts
                if len(parts)!=6 or parts[:3]!=("openscene-v1.1","sensor_blobs","test") or not member.isfile():
                    continue
                rel="/".join(parts[3:])
                if rel in missing and ".." not in parts:
                    target=DEST/"images"/rel
                    target.parent.mkdir(parents=True,exist_ok=True)
                    tmp=target.with_suffix(".part")
                    tmp.write_bytes(tar.extractfile(member).read())
                    tmp.replace(target)
                    missing.remove(rel)
                    if not missing:
                        break
        if missing:
            raise ValueError(f"Missing {len(missing)} camera files in shard {shard}")
    print("All four-frame packets available",flush=True)


if __name__=="__main__":
    prepare()
