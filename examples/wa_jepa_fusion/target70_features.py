"""Build sensor-only value features, and navtrain-only counterfactual continuation labels."""
from functools import lru_cache
from pathlib import Path
import pickle
from target70_sensor import ns,nav,np,packets,CameraRoadPlanner,threadpool_limits,Image,rule
from target70_bank import read,sha,LAB,DEST,bank
from run_navtest import poses,relative
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from shapely import contains_xy
from qinmeng_worldmodel.peer_path_guard import corners,overlap


@lru_cache(maxsize=64)
def polygons(city,x,y):
    api=get_maps_api(str(nav.MAPS),nav.MAPS.name,city)
    layers=[Layer.ROADBLOCK,Layer.INTERSECTION,Layer.CARPARK_AREA]
    region=api.get_proximal_map_objects(Point2D(x,y),200.,layers)
    return [o.polygon for k in layers for o in region[k]]


def absolute(seq,origin):
    a,b,heading=origin
    c,s=np.cos(heading),np.sin(heading)
    return seq+np.array([0.,0.,heading]) if a==b==heading==0. else np.concatenate([
        seq[...,:2]@np.array([[c,s],[-s,c]])+[a,b],seq[...,2:3]+heading],axis=-1)


def observed(frames,xyz,i):
    # Training targets only. Positions are moved into the same global axes as the ego.
    boxes=[]
    for j in range(i+1,i+17):
        frame=frames[j]
        ann=frame["anns"]
        step=[]
        for raw,name in zip(ann["gt_boxes"],ann["gt_names"]):
            if name not in ("vehicle","pedestrian","bicycle") or np.linalg.norm(raw[:2])>38:
                continue
            pose=absolute(raw[[0,1,6]],xyz[j])
            step.append(np.r_[pose,raw[3:5]])
        boxes.append(step)
    return boxes


def passes(world,polys,boxes):
    points=corners(world)
    inside=np.zeros(points.shape[:-1],bool)
    for poly in polys:
        inside |= contains_xy(poly,points[...,0],points[...,1])
    valid=inside.all(axis=(1,2))
    for j,others in enumerate(boxes):
        for box in others:
            valid &= ~overlap(world[:,j],box)
    return valid


def supervision(frames,xyz,i,executed):
    origin=xyz[i]
    first=absolute(executed,origin)
    polys=polygons(frames[i]["map_location"],*np.round(origin[:2]/50.)*50.)
    boxes=observed(frames,xyz,i)
    now=passes(first,polys,boxes[:8])
    tail=relative(xyz[i+9:i+17],xyz[i+8]).astype(float)
    choices=bank(tail.tolist())
    following=np.array([absolute(np.array([choices[0],choices[4],choices[5]]),x[-1]) for x in first])
    feasible=passes(following.reshape(-1,8,3),polys,boxes[8:]).reshape(-1,3)
    return np.stack([1.-now.astype(float),1.-now*feasible.mean(axis=1)],axis=1)


def features(planner,paths,cam,image_path,v,acc):
    with Image.open(image_path) as im:
        rgb=np.array(im.convert("RGB"))
    logits=planner.semantics.logits(rgb)
    executed=planner.executed(np.asarray(paths,float),v,acc)
    points=rule.footprints(executed)
    xy=points.reshape(-1,2)
    visible,semantic=planner.semantics.features(logits,rgb.shape,cam,xy)
    support=(xy[:,0]>=5)&(xy[:,0]<=41)&(np.abs(xy[:,1])<=4)
    values=np.zeros((len(xy),6))
    values[visible,:4]=np.column_stack([semantic[:,2],semantic[:,3],semantic[:,13:].sum(1),np.ones(len(semantic))])
    if (support&visible).any():
        values[support&visible,4]=planner.readout.predict_proba(semantic[support[visible]])[:,1]
        values[support&visible,5]=1.
    a=values.reshape(len(paths),3,10,4,6)
    pooled=[]
    for low,high in ((0,4),(4,8),(8,10)):
        piece=a[:,:,low:high]
        pooled.extend([piece.mean(axis=(1,2,3)),piece.max(axis=(1,2,3)),
                       piece[:,0].mean(axis=1).reshape(len(paths),-1),
                       piece[:,1:].mean(axis=(2,3)).reshape(len(paths),-1)])
    step=np.diff(np.pad(executed,((0,0),(1,0),(0,0))),axis=1)
    speed=2.*np.linalg.norm(step[:,:,:2],axis=2)
    change=np.diff(speed,axis=1)
    extra=np.column_stack([speed[:,0],speed[:,-1],speed.mean(1),change.max(1),change.min(1),
                           np.linalg.norm(v)*np.ones(len(paths)),speed[:,-1]-np.linalg.norm(v),
                           np.max(np.abs(step[:,:,2]),axis=1),executed[:,3],executed[:,-1],
                           np.tile(np.r_[v,acc],(len(paths),1))])
    return np.column_stack([extra,*pooled]),executed


def train_rows(planner):
    source=read(LAB/"navhard-turn-v1/calibration.json")
    protocol=read(LAB/"navtrain-semantic-road-v1/protocol.json")
    folder=ns.SPLITS/"scene_filter"
    def cfg(key):
        return ns.yaml.load((folder/(key+".yaml")).read_bytes(),Loader=getattr(ns.yaml,"CSafeLoader",ns.yaml.SafeLoader))
    train=cfg("navtrain")
    names=set(train["log_names"])
    allowed=set(train["tokens"])
    parent=lambda n:"_".join(n.split("_")[:2])
    excluded={parent(n) for k in ("navtest","navhard_two_stage") for n in cfg(k)["log_names"]}
    assert not set(protocol["train"])&set(protocol["holdout"])
    for log,meta in source["log_sources"].items():
        drive=parent(log)
        path=LAB/"data/logs"/(log+".pkl")
        assert drive not in excluded and log in names and sha(path)==meta["sha256"]
        assert drive in set(protocol["train"])|set(protocol["holdout"])
        frames=pickle.loads(path.read_bytes())
        xyz=poses(frames)
        for i in range(3,len(frames)-16):
            f=frames[i]
            if f["token"] not in allowed:
                continue
            dt=np.diff([r["timestamp"] for r in frames[i-3:i+17]])/1.e6
            if not ((dt>.40)&(dt<.55)).all():
                continue
            cam=f["cams"]["CAM_F0"]
            roots=[LAB/"navtrain-camera-road-v1/train-images",LAB/"data/images",ns.BASE/"data/images"]
            img=next((root/cam["data_path"] for root in roots if (root/cam["data_path"]).is_file()),None)
            if img is None:
                continue
            ref=relative(xyz[i+1:i+9],xyz[i])
            candidates=bank(ref.tolist())
            state=f["ego_dynamic_state"]
            x,actual=features(planner,candidates,cam,img,state[:2],state[2:4])
            y=supervision(frames,xyz,i,actual)
            yield f["token"],drive,drive in protocol["train"],x,y,np.asarray(candidates)
        print("training log",drive,flush=True)


def run():
    planner=CameraRoadPlanner(LAB/"navtrain-camera-road-v1/segformer-b0.onnx",
        LAB/"navtrain-semantic-road-v1/camera-road.pkl","526e37cb7d0a8b5c031b1749dd44331c2954c4351a0822bb90971f48f11dfd32")
    source=sha(Path(__file__))
    target=DEST/"training.npz"
    if not target.exists() or not (DEST/"training.json").exists():
        rows=list(train_rows(planner))
        fields=("token","drive","fit","x","y","paths")
        arrays={k:np.asarray(col) for k,col in zip(fields,zip(*rows))}
        assert len(set(arrays["token"]))==len(rows) and np.isfinite(arrays["x"]).all()
        np.savez_compressed(target,**arrays)
        ns.write_json(DEST/"training.json",dict(source=source,data=sha(target),protocol=sha(DEST/"VALUE.md")))
        print("navtrain",len(rows),len(set(arrays["drive"])),flush=True)
    assert read(DEST/"training.json")["source"]==source and read(DEST/"training.json")["data"]==sha(target)
    out=[]
    for group,t,cam,name,v,acc,paths in packets():
        x,_=features(planner,paths,cam,name,v,acc)
        out.append((t,group,x,np.asarray(paths)))
        if len(out)%100==0:
            print("evaluation features",len(out),flush=True)
    fields=("token","panel","x","paths")
    arrays={k:np.asarray(col) for k,col in zip(fields,zip(*out))}
    assert len(out)==376 and np.isfinite(arrays["x"]).all()
    assert set(arrays["token"]).isdisjoint(np.load(target)["token"])
    output=DEST/"observations.npz"
    np.savez_compressed(output,**arrays)
    ns.write_json(DEST/"observations.json",dict(source=source,data=sha(output),bank=sha(DEST/"bank.json")))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
