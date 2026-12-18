"""Search mature navtrain prefixes for junctions where different speeds could change signal compliance."""
import hashlib
import pickle
from collections import Counter
from pathlib import Path

from component_cohort import read
from continual_inputs import OUT, REPO, digest, save
from navhard_score import SPLITS, native, yaml
from panel import parent_id

DEST=OUT/"signal-selector-v1"
PROTOCOL=REPO/"refine-logs/wa-jepa-qinmeng/continual-openscene/SIGNAL_SELECTOR.md"


def freeze(file,obj):
    if file.exists() and read(file)!=obj:
        raise ValueError(f"Frozen artifact changed: {file.name}")
    save(file,obj)


def rank(token):
    return hashlib.sha256(("signal-selector-v1|"+token).encode()).hexdigest()


def load_split(name):
    return yaml.load((SPLITS/f"scene_filter/{name}.yaml").read_bytes(),Loader=getattr(yaml,"CSafeLoader",yaml.SafeLoader))


def run():
    nav=native()
    from early_signal_policy import SignalMap,red_target,get_pacifica_parameters
    from run_navtest import poses
    from math import hypot
    cfg=load_split("navtrain")
    legal=set(cfg["tokens"])
    logs=set(cfg["log_names"])
    roots=[OUT/"data/logs",OUT/"persistent-signal-v1/fresh/data/logs",OUT/"early-signal-navsim-v1/data/logs",
           OUT/"early-signal-disagreements-v1/data/logs",OUT/"motion-stable-road-v1/fresh-turns/logs"]
    lookup={f.stem:f for d in roots for f in d.glob("*.pkl") if f.stem in logs and f.stem<"2021.10.01"}
    idx={s:int(k.rsplit("_",1)[1]) for k,ls in read(OUT/"archives/trainval_index.json").items() for s in ls}
    car=get_pacifica_parameters()
    maps={}
    candidates=[]
    counts=Counter()
    for name,source in sorted(lookup.items()):
        frames=pickle.loads(source.read_bytes())
        xyz=poses(frames)
        for i in range(3,len(frames)-10):
            f=frames[i]
            if f["token"] not in legal or not f["roadblock_ids"]:
                continue
            if any(not 400000<frames[j+1]["timestamp"]-frames[j]["timestamp"]<550000 for j in range(i-3,i+10)):
                continue
            counts["eligible"]+=1
            speed=hypot(*f["ego_dynamic_state"][:2])
            if speed<1. or not any(light[1] for light in f["traffic_lights"]):
                continue
            city=f["map_location"]
            if city not in maps:
                maps[city]=SignalMap(city)
            obs=dict(xy=xyz[i,:2],yaw=xyz[i,2],route=f["roadblock_ids"],lights=f["traffic_lights"])
            target=red_target(obs,speed*1.5,maps[city],car)
            if target is None:
                continue
            candidates.append(dict(log=name,file=str(source),frame=i,token=f["token"],cutoff=int(f["timestamp"]),
                mature=int(frames[i+10]["timestamp"]),shard=idx[name],speed=speed,
                approx_seconds=round((target[0]+1.)/speed,4),connector=target[1]))
    freeze(DEST/"mine.json",dict(protocol=digest(PROTOCOL),logs=len(lookup),eligible=counts["eligible"],candidates=candidates,
                                 sources={k:digest(p) for k,p in lookup.items()}))
    for shard,n in Counter(r["shard"] for r in candidates).most_common():
        rows=[r for r in candidates if r["shard"]==shard]
        print(shard,n,len({parent_id(r["log"]) for r in rows}),sum(2<r["approx_seconds"]<5 for r in rows),flush=True)
    print("Mined",len(candidates),"from",len(lookup),"logs and",counts["eligible"],"official origins",flush=True)


if __name__=="__main__":
    run()
