"""Register a later navtest shadow panel, stage its official images, and sign the incumbent's bank."""
import csv
import pickle
import tarfile
from pathlib import Path,PurePosixPath

from component_cohort import BASE,IMAGE_ROOTS,MANIFEST,read
from continual_inputs import CAMS,OUT,digest,save
from panel import parent_id
from signal_mine import DEST,PROTOCOL,freeze,load_split,rank

ROOTS=(*IMAGE_ROOTS,DEST/"images")
GATE=DEST/"gate.json"
ARCHIVE=OUT/"archives/openscene_sensor_test_camera_8.tgz"
SHA="9f026e4a78d7ff73e1389b84c568d9af17b802d2df5fd4e2fe91a7412299e543"


def stage(rows,archive,split):
    needed=set()
    for file in {r["file"] for r in rows}:
        frames=pickle.loads(Path(file).read_bytes())
        for r in rows:
            if r["file"]==file:
                needed.update(f["cams"][cam]["data_path"] for f in frames[r["frame"]-3:r["frame"]+1] for cam in CAMS)
    missing={p for p in needed if not any((root/p).is_file() for root in ROOTS)}
    if missing:
        with tarfile.open(archive,"r|gz") as tar:
            for member in tar:
                parts=PurePosixPath(member.name).parts
                if len(parts)!=6 or parts[:3]!=("openscene-v1.1","sensor_blobs",split) or not member.isfile():
                    continue
                rel="/".join(parts[3:])
                if rel in missing and ".." not in parts:
                    dest=DEST/"images"/rel
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    tmp=dest.with_suffix(".part")
                    tmp.write_bytes(tar.extractfile(member).read())
                    tmp.replace(dest)
                    missing.remove(rel)
                    if not missing:
                        break
        if missing:
            raise ValueError("Missing requested camera views")


def register():
    cfg=load_split("navtest")
    legal=set(cfg["tokens"])
    v1=read(MANIFEST)
    used={r["token"] for r in read(OUT/"panel.json")}|{r["token"] for r in v1["holdout"]}
    used.update(r["token"] for r in read(BASE/"predictions.json")["rows"])
    with (OUT/"navhard-local-v1/stage_one.jsonl").open(encoding="utf8") as f:
        import json
        used.update(json.loads(line)["token"] for line in f if line.strip())
    for path in OUT.rglob("*.csv"):
        if {"signal-selector-v1","archives","data"}.intersection(path.parts):
            continue
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            keys=[k for k in reader.fieldnames or [] if k.lower() in ("token","origin_token","scene_token","current_token")]
            if keys:
                used.update(row[k] for row in reader for k in keys)
    old={parent_id(r["log"]) for part in ("train","holdout") for r in v1[part]}
    names=read(OUT/"archives/test_index.json")["openscene_sensor_test_8"]
    rows=[]
    for name in names:
        if name<"2021.10.01" or name not in cfg["log_names"] or parent_id(name) in old:
            continue
        file=OUT/"navhard-local-v1/data/logs"/(name+".pkl")
        frames=pickle.loads(file.read_bytes())
        eligible={i for i in range(3,len(frames)-10) if frames[i]["token"] in legal and frames[i]["roadblock_ids"]
            and not any(f["token"] in used for f in frames[max(0,i-13):i+14])
            and all(400000<frames[j+1]["timestamp"]-frames[j]["timestamp"]<550000 for j in range(i-3,i+10))}
        starts=sorted((i for i in eligible if i+1 in eligible),key=lambda i:rank(frames[i]["token"]))
        chosen=set()
        for i in starts:
            if i not in chosen and i+1 not in chosen:
                chosen.update((i,i+1))
                if len(chosen)==24:
                    break
        rows.extend(dict(log=name,file=str(file),frame=i,token=frames[i]["token"],cutoff=int(frames[i]["timestamp"])) for i in sorted(chosen))
    if len(rows)!=48 or len({parent_id(r["log"]) for r in rows})!=2 or len({r["token"] for r in rows})!=48:
        raise ValueError("Requested matched panel unavailable")
    if digest(ARCHIVE)!=SHA:
        raise ValueError("Invalid official archive")
    freeze(GATE,dict(protocol=digest(PROTOCOL),rows=rows,source=digest(MANIFEST),archive=SHA,
                logs={p:digest(Path(p)) for p in {r["file"] for r in rows}}))
    print("Frozen 48 fresh navtest origins on two October drives",flush=True)
    stage(rows,ARCHIVE,"test")


def bank(panel=GATE):
    from component_agent import ComponentAgent
    from component_model import decide,WEIGHT_FILE
    from navhard_qinmeng_data import original_packet
    from signal_teach import inputs
    import numpy as np
    info=read(panel)
    agent=ComponentAgent()
    agent.initialize()
    previous=None
    for j,r in enumerate(info["rows"],1):
        file=DEST/(panel.stem+"-banks")/(r["token"]+".json")
        if file.exists():
            if read(file)["gate"]!=digest(panel):
                raise ValueError("Different bank registration")
            continue
        if previous!=r["file"]:
            path=Path(r["file"])
            if info["logs"][r["file"]]!=digest(path):
                raise ValueError("Gate source differs")
            frames=pickle.loads(path.read_bytes())
            previous=r["file"]
        i=r["frame"]
        if frames[i]["token"]!=r["token"]:
            raise ValueError("Wrong origin")
        packet=original_packet(frames,i,agent.get_sensor_config(),ROOTS)
        b=agent.engine.actions(packet)
        a=decide(b,agent.models,agent.old,np)["actions"]["component"]
        save(file,dict(gate=digest(panel),parent=digest(WEIGHT_FILE),token=r["token"],a=a,allowed=b["allowed"],
            paths=b["paths"],x=inputs(packet,b["paths"][0],b["paths"][1])))
        if j%8==0 or j==1:
            print("Gate parent",j,len(info["rows"]),flush=True)


if __name__=="__main__":
    register()
    bank()
