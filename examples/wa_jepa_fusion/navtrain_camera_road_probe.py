"""Can a camera recover drivable-surface information on held-out navtrain drives?"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import PurePosixPath
import pickle
import tarfile

os.environ["OMP_NUM_THREADS"] = "4"
from navhard_turn_trial import BASE, CAL, OUT, SPLITS, digest, nav, np, parent_id, record, yaml
from motion_plan_road import LAYERS, Point2D, city_map
from run_navtest import poses
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from PIL import Image
import cv2
import shapely


DEST = OUT / "navtrain-camera-road-v1"
GRID = np.stack(np.meshgrid(np.arange(5., 42., 2.), np.arange(-14., 14.1, 1.)), axis=-1).reshape(-1, 2)


def dataset():
    logs = json.loads(CAL.read_bytes())["log_sources"]
    train = yaml.load((SPLITS / "scene_filter/navtrain.yaml").read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    allowed = set(train["tokens"])
    rows = []
    for name, source in logs.items():
        path = OUT / "data/logs" / (name + ".pkl")
        if name not in train["log_names"] or digest(path) != source["sha256"]:
            raise ValueError("Training source changed")
        with path.open("rb") as f:
            frames = pickle.load(f)
        xyz = poses(frames)
        for frame, origin in zip(frames, xyz, strict=True):
            if frame["token"] not in allowed:
                continue
            if not np.allclose(frame["lidar2ego"], np.eye(4)):
                raise ValueError("Unexpected coordinate frame for training camera")
            rows.append((parent_id(name),frame["map_location"],origin,frame["cams"]["CAM_F0"]))
    return rows


def images_for(rows):
    root = DEST / "train-images"
    existing = OUT / "data/images"
    required = {c["data_path"] for _,_,_,c in rows}
    missing = {p for p in required if not (existing/p).is_file() and not (root/p).is_file()}
    def extract(archive):
        with tarfile.open(archive,"r|gz") as tgz:
            for member in tgz:
                parts = PurePosixPath(member.name).parts
                if len(parts)!=6 or parts[:3]!=("openscene-v1.1","sensor_blobs","trainval") or not member.isfile():
                    continue
                rel = "/".join(parts[3:])
                if rel not in missing:
                    continue
                path = root / rel
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(tgz.extractfile(member).read())
                tmp.replace(path)
    if missing:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(extract, sorted((OUT/"archives").glob("openscene_sensor_trainval_camera_*.tgz"))))
    result = {rel:(existing/rel if (existing/rel).is_file() else root/rel) for rel in required}
    if not all(p.is_file() for p in result.values()):
        raise ValueError("Missing navtrain front images")
    return result


def visual_features(rgb, calibration, xy):
    # Same undistorted pinhole projection as NAVSIM's camera visualization.
    points = np.column_stack((xy,np.zeros(len(xy))))
    local = (points - calibration["sensor2lidar_translation"]) @ np.linalg.inv(calibration["sensor2lidar_rotation"]).T
    projection = local @ calibration["cam_intrinsic"].T
    uv = projection[:,:2] / np.maximum(1e-6,local[:,2:])
    w,h = rgb.shape[1],rgb.shape[0]
    visible = (local[:,2]>0) & (uv[:,0]>8) & (uv[:,0]<w-9) & (uv[:,1]>8) & (uv[:,1]<h-9)
    small = cv2.resize(rgb,(w//4,h//4),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    u,v = np.round(uv[visible] / 4).astype(int).T
    retina = [xy[visible], small[v,u]]
    for side in (3,11):
        mean = cv2.blur(small,(side,side))
        second = cv2.blur(small*small,(side,side))
        retina.extend([mean[v,u],np.sqrt(np.maximum(0.,second[v,u]-mean[v,u]**2))])
    return visible,np.column_stack(retina)


def road_target(city, origin, xy):
    x,y,yaw = origin
    world = (xy[:,0]+1j*xy[:,1])*np.exp(1j*yaw)+complex(x,y)
    layers = city_map(city).get_proximal_map_objects(Point2D(x,y),65.,list(LAYERS))
    inside = np.zeros(len(xy),dtype=bool)
    for layer in LAYERS:
        for obj in layers[layer]:
            inside |= shapely.contains_xy(obj.polygon,world.real,world.imag)
    return ~inside


def main(semantic=False):
    rows = dataset()
    drives = sorted({r[0] for r in rows}, key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    if len(drives)!=10:
        raise ValueError("Expected the frozen ten independent training drives")
    held = set(drives[:3])
    rule = dict(schema="navtrain-camera-road-probe-v1", source_calibration_sha256=digest(CAL),
                train=sorted(set(drives)-held), holdout=sorted(held), grid="5..41m every 2m forward, +/-14m every 1m lateral",
                input="current front RGB, camera calibration and local query coordinate",
                teacher="navtrain-only roadblock, intersection and carpark polygons; horizontal ground plane",
                control="same classifier and training points using only local query coordinates",
                threshold=.90, near_path_width_m=4., minimum_holdout_precision=.90, minimum_holdout_recall=.10,
                minimum_drives_with_alert=2, require_lower_drive_mean_brier=True,
                estimator=dict(max_iter=90,max_leaf_nodes=15,l2_regularization=1.,early_stopping=False,random_state=1729))
    output = DEST
    extractor = None
    if semantic:
        from navhard_semantic_road import MODEL_SHA256, RoadSemantics
        network = DEST / "segformer-b0.onnx"
        if digest(network)!=MODEL_SHA256:
            raise ValueError("Unexpected public segmentation checkpoint")
        extractor = RoadSemantics(network)
        output = OUT / "navtrain-semantic-road-v1"
        rule.update(schema="navtrain-semantic-road-probe-v1",onnx_sha256=MODEL_SHA256,
                    public_weights="Xenova/segformer-b0-finetuned-cityscapes-1024-1024@b80b5da (NVIDIA Cityscapes B0)",
                    readout="Local XY and all 19 frozen per-pixel class probabilities; 512x288 RGB")
    record(output/"protocol.json",rule)
    images = images_for(rows)
    print(f"{len(rows)} navtrain frames ready, {len(held)} holdout drives",flush=True)
    xs,ys,ds=[],[],[]
    for drive,city,origin,cam in rows:
        with Image.open(images[cam["data_path"]]) as im:
            rgb = np.asarray(im.convert("RGB"))
            if extractor is None:
                visible,features = visual_features(rgb,cam,GRID)
            else:
                visible,features = extractor.features(extractor.logits(rgb),rgb.shape,cam,GRID)
        labels = road_target(city,origin,GRID[visible])
        xs.append(features)
        ys.append(labels)
        ds.append(np.full(len(labels),drives.index(drive)))
    x,y,d = np.concatenate(xs),np.concatenate(ys),np.concatenate(ds)
    train = d >= len(held)
    result = {}
    for label,features in (("locations",x[:,:2]),("camera",x)):
        model = HistGradientBoostingClassifier(**rule["estimator"])
        with threadpool_limits(limits=4):
            model.fit(features[train],y[train])
            probs = model.predict_proba(features[~train])[:,1]
        target,group,near = y[~train],d[~train],np.abs(x[~train,1])<=rule["near_path_width_m"]
        by_drive = []
        for i in range(len(held)):
            mask = near & (group==i)
            by_drive.append(dict(drive=drives[i],cells=int(mask.sum()), positives=int(target[mask].sum()),
                                 brier=float(np.mean((probs[mask]-target[mask])**2)),
                                 alerts=int(np.sum(probs[mask]>=rule["threshold"]))))
        alerted = near & (probs>=rule["threshold"])
        hits = int(target[alerted].sum())
        result[label] = dict(all_visible_brier=float(np.mean((probs-target)**2)),near_path=by_drive,
                             near_drive_mean_brier=float(np.mean([r["brier"] for r in by_drive])),
                             alerts=int(alerted.sum()), hits=hits, positives=int(target[near].sum()),
                             precision=hits/max(1,int(alerted.sum())),recall=hits/max(1,int(target[near].sum())))
        if label=="camera":
            model_path = output/"camera-road.pkl"
            if not model_path.exists():
                model_path.write_bytes(pickle.dumps(model,protocol=5))
    camera,prior = result["camera"],result["locations"]
    passed = (camera["near_drive_mean_brier"]<prior["near_drive_mean_brier"]
              and camera["precision"]>=rule["minimum_holdout_precision"]
              and camera["recall"]>=rule["minimum_holdout_recall"]
              and sum(r["alerts"]>0 for r in camera["near_path"])>=rule["minimum_drives_with_alert"])
    result.update(frames=len(rows),train_frames=sum(r[0] not in held for r in rows),
                  holdout_frames=sum(r[0] in held for r in rows), train_cells=int(train.sum()),
                  holdout_cells=int((~train).sum()),pass_gate=passed,model_sha256=digest(output/"camera-road.pkl"))
    record(output/"holdout.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic",action="store_true")
    main(parser.parse_args().semantic)
