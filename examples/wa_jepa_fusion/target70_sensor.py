"""Issue two camera-only rerankers separately from any access to the scoring ledger."""
import sys,pickle,hashlib
from pathlib import Path
from functools import lru_cache

import navhard_score as ns
nav=ns.native()
np=nav.np
from PIL import Image
from threadpoolctl import threadpool_limits
from navhard_semantic_planner import CameraRoadPlanner
from target70_bank import LAB,DEST,HARD,PRIOR,A,read,sha,bank,checksum
sys.path.insert(0,str(LAB.parents[1]))
from qinmeng_worldmodel import continuation_guard as rule


@lru_cache(maxsize=2)
def frames(path):
    return pickle.loads(path.read_bytes())


def packets():
    synthetic={r["token"]:r["source"] for path in (HARD/"stage2-cache-sources").glob("*.json") for r in (read(path),)}
    roots=[HARD/"data/original-sensors",ns.BASE/"data/images",LAB/"data/images",LAB/"navtest-qinmeng-v1/sparse/images",
           *LAB.glob("*/images"),*LAB.glob("*/*/images")]
    roster=read(DEST/"bank.json")["rows"]
    originals=read(HARD/"original-image-manifest.json")
    def original(t,frame,label,paths):
        assert frame["token"]==t
        cam=frame["cams"]["CAM_F0"]
        raw=np.asarray(frame["ego_dynamic_state"],dtype=np.float32)
        name=next(root/cam["data_path"] for root in roots if (root/cam["data_path"]).is_file())
        return label,t,cam,name,raw[:2],raw[2:4],paths
    for t,info in roster.items():
        if info["stage"]==0:
            log=originals[t]["log"]
            file=next(d/(log+".pkl") for d in (HARD/"data/logs",LAB/"data/logs",ns.BASE/"data/logs") if (d/(log+".pkl")).is_file())
            yield original(t,next(f for f in frames(file) if f["token"]==t),"hard",info["paths"])
        else:
            with (HARD/"data/synthetic-scenes"/synthetic[t]).open("rb") as f:
                scene=ns.PortableSceneUnpickler(f).load()
            frame=scene["frames"][3]
            assert scene["scene_metadata"]["num_history_frames"]==4 and frame["token"]==t
            cam={k.lower():v for k,v in frame["camera_dict"].items()}["cam_f0"]
            ego=frame["ego_status"]
            yield "hard",t,cam,HARD/"data/synthetic-sensors"/cam["data_path"],ego["ego_velocity"],ego["ego_acceleration"],info["paths"]
    for t,r in read(PRIOR/"regular.json").items():
        yield original(t,frames(LAB.parent/r["source"])[r["i"]],"regular",bank(r["poses"]))
    for r in read(LAB/"navtest-qinmeng-v1/shard30/predictions.json"):
        yield original(r["token"],frames(ns.BASE/"data/logs"/(r["log"]+".pkl"))[r["index"]],"shard",bank(r["qinmeng"]))


def issue():
    planner=CameraRoadPlanner(LAB/"navtrain-camera-road-v1/segformer-b0.onnx",
                 LAB/"navtrain-semantic-road-v1/camera-road.pkl","526e37cb7d0a8b5c031b1749dd44331c2954c4351a0822bb90971f48f11dfd32")
    rows={}
    for panel,t,cam,name,v,acc,paths in packets():
        with Image.open(name) as image:
            rgb=np.asarray(image.convert("RGB"))
        executed=planner.executed([np.asarray(p,dtype=np.float64) for p in paths],v,acc)
        pts=rule.footprints(executed)
        xy=pts.reshape(-1,2)
        logits=planner.semantics.logits(rgb)
        visible,features=planner.semantics.features(logits,rgb.shape,cam,xy)
        support=(xy[:,0]>=5.)&(xy[:,0]<=41.)&(np.abs(xy[:,1])<=4.)
        use=visible&support
        danger=np.zeros(len(xy))
        actor=np.zeros(len(xy),bool)
        if use.any():
            danger[use]=planner.readout.predict_proba(features[support[visible]])[:,1]
        actor[visible]=features[:,2+11:].sum(axis=1)>=.5
        args=[value.reshape(pts.shape[:-1]) for value in (danger,use,actor)]
        records={k:rule.rank(paths,*args,extension=(k=="lookahead")) for k in ("local","lookahead")}
        assert t not in rows
        rows[t]=dict(panel=panel,image=sha(name),paths=paths,choices=records)
        if len(rows)%50==0:
            print("issued",len(rows),flush=True)
    assert len(rows)==376
    for panel in ("hard","regular","shard"):
        subset=[r for r in rows.values() if r["panel"]==panel]
        print(panel,len(subset),[sum(bool(r["choices"][a]["action"]) for r in subset) for a in ("local","lookahead")])
    ns.write_json(DEST/"sensor.json",dict(rows=rows,source=sha(Path(__file__)),module=sha(Path(rule.__file__)),
       protocol=sha(DEST/"SENSOR.md"),bank=sha(DEST/"bank.json")))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        issue()
