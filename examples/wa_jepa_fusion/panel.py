"""Predeclare physical-log partitions and deterministic, adjacent four-second test windows."""
from pathlib import Path, PurePosixPath
import json
import pickle
import shutil
import sys
import tarfile

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "outputs/wa-jepa-official"
OUT = REPO / "outputs/wa-jepa-fusion"
sys.path.insert(0,str(BASE/"runtime"))
import yaml

SHARDS = (("trainval",146,"train"),("trainval",144,"train"),("test",19,"shadow"),("test",15,"shadow"),
          ("test",25,"final"),("test",29,"final"))
CAMS = ("CAM_L0","CAM_F0","CAM_R0","CAM_B0")

def parent_id(log):
    return "_".join(log.split("_")[:2])

def choose(indices):
    # Two non-overlapping triples, centered at 1/4 and 3/4 of eligible origins.
    allowed = set(indices)
    starts = [i for i in indices if all(j in allowed for j in range(i,i+3))]
    if not starts:
        return indices[:3]
    first = starts[len(starts)//4]
    later = [i for i in starts if i >= first+14]
    second = min(later,key=lambda i:abs(i-starts[3*len(starts)//4])) if later else None
    return list(range(first,first+3)) + (list(range(second,second+3)) if second is not None else [])

def group_name(split,num):
    return "trainval" if split=="trainval" else f"test{num}"

def prepare(group):
    archives = OUT/"archives"
    folder = OUT/"data"
    (folder/"logs").mkdir(parents=True,exist_ok=True)
    # Index files are from the same public dataset as the verified archives.
    seen = {parent_id(x) for x in json.loads((BASE/"data/manifest.json").read_text())["logs"]}
    groups = {}
    wanted = {}
    panel = []
    for split,num,role in SHARDS:
        index=json.loads((archives/f"{split}_index.json").read_text())
        logs = sorted(index[f"openscene_sensor_{split}_{num}"])
        for log in logs:
            pid = parent_id(log)
            if pid not in seen:
                wanted[log] = (split,num,role)
                seen.add(pid)
    wanted={log:v for log,v in wanted.items() if group_name(v[0],v[1])==group}
    for split,file in (("test",BASE/"openscene_metadata_test.tgz"),("trainval",archives/"openscene_metadata_trainval.tgz")):
        if not any(v[0]==split for v in wanted.values()):
            continue
        with tarfile.open(file,"r|gz") as archive:
            for member in archive:
                parts=PurePosixPath(member.name).parts
                if not member.isfile() or len(parts)!=4 or parts[:3]!=("openscene-v1.1","meta_datas",split):
                    continue
                log=Path(parts[-1]).stem
                if log in wanted and wanted[log][0]==split:
                    with (folder/"logs"/(log+".pkl")).open("wb") as stream:
                        shutil.copyfileobj(archive.extractfile(member),stream)
    test_cfg=BASE/"navsim-v2.2/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
    test_tokens=set(yaml.safe_load(test_cfg.read_text())["tokens"])
    for log,(split,num,role) in sorted(wanted.items()):
        with (folder/"logs"/(log+".pkl")).open("rb") as stream:
            frames=pickle.load(stream)
        indices=[i for i in range(3,len(frames)-10) if frames[i]["roadblock_ids"] and
                 (split=="trainval" or frames[i]["token"] in test_tokens) and
                 all(400000 < frames[j+1]["timestamp"]-frames[j]["timestamp"] < 550000 for j in range(i-3,i+10))]
        for i in choose(indices):
            row=dict(log=log,physical=parent_id(log),role=role,shard=num,index=i,token=frames[i]["token"],
                     timestamp=frames[i]["timestamp"],city=frames[i]["map_location"])
            panel.append(row)
            paths=groups.setdefault((split,num),set())
            for frame in frames[i-3:i+1]:
                paths.update(frame["cams"][cam]["data_path"] for cam in CAMS)
    for split,num,role in SHARDS:
        if group_name(split,num)!=group:
            continue
        required=groups.get((split,num),set())
        found=set()
        file=archives/f"openscene_sensor_{split}_camera_{num}.tgz"
        with tarfile.open(file,"r|gz") as archive:
            for member in archive:
                parts=PurePosixPath(member.name).parts
                if len(parts)!=6 or parts[:3]!=("openscene-v1.1","sensor_blobs",split):
                    continue
                rel="/".join(parts[3:])
                if rel not in required or not member.isfile():
                    continue
                dest=folder/"images"/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open("wb") as stream:
                    shutil.copyfileobj(archive.extractfile(member),stream)
                found.add(rel)
        assert found==required,(num,len(found),len(required))
    assert panel
    assert len({x["token"] for x in panel})==len(panel)
    dest=OUT/f"panel-{group}.json"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(panel,indent=1))
    tmp.replace(dest)
    print({s:(sum(x["role"]==s for x in panel),len({x["physical"] for x in panel if x["role"]==s})) for s in ("train","shadow","final")},flush=True)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=("trainval","test25","test19","test15","test29","merge"))
    group=parser.parse_args().group
    if group=="merge":
        rows=[r for g in dict.fromkeys(group_name(s,n) for s,n,_ in SHARDS) for r in json.loads((OUT/f"panel-{g}.json").read_text())]
        assert len(set(r["token"] for r in rows))==len(rows)
        (OUT/"panel.json").write_text(json.dumps(rows,indent=1))
    else:
        prepare(group)
