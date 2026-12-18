"""Select independent adjacent navtrain examples before inspecting their futures."""
import json
import hashlib
import pickle
from pathlib import Path

from navtrain_camera_road_probe import images_for
from navhard_turn_trial import BASE, CAL, OUT, SPLITS, nav, np, parent_id, record, yaml
from navhard_infer import AgentInput, SceneReader, load_original, synthetic_input, LOCAL


RUN = OUT / "navhard-qinmeng-adapt-v1"
CAMERAS = ("CAM_L0","CAM_F0","CAM_R0","CAM_B0")


def prepare():
    settings = json.loads((OUT/"navtrain-semantic-road-v1/protocol.json").read_bytes())
    train = yaml.load((SPLITS/"scene_filter/navtrain.yaml").read_bytes(),Loader=getattr(yaml,"CSafeLoader",yaml.SafeLoader))
    allowed = set(train["tokens"])
    result, files = [], []
    for name in sorted(json.loads(CAL.read_bytes())["log_sources"]):
        frames=load_original(OUT/"data/logs"/(name+".pkl"))
        subset = "fit" if parent_id(name) in settings["train"] else "validation"
        candidates=[]
        for i in range(4,len(frames)-8):
            if not {frames[i-1]["token"],frames[i]["token"]}<=allowed:
                continue
            if len({np.argmax(f["driving_command"]) for f in frames[i-3:i+1]})>1:
                continue
            if all(400000<frames[j+1]["timestamp"]-frames[j]["timestamp"]<550000 for j in range(i-3,i+8)):
                candidates.append(i)
        order=sorted(candidates,key=lambda i:hashlib.sha256(frames[i]["token"].encode()).digest())
        chosen=[]
        for i in order:
            if all(abs(i-j)>=12 for j in chosen):
                chosen.append(i)
            if len(chosen)==2:
                break
        for i in chosen:
            result.append(dict(log=name,index=i,token=frames[i]["token"],prior_token=frames[i-1]["token"],subset=subset))
            files.extend((None,None,None,f["cams"][cam]) for f in frames[i-4:i+1] for cam in CAMERAS)
    record(RUN/"training-origins.json", result)
    images_for(files)
    print("Paired navtrain clips",len(result),flush=True)


def original_packet(frames,i,sensors,roots):
    # Some navtrain images were already present in the earlier archive, so a single
    # root need not cover the whole packet. Join per-camera images after the official ego conversion.
    hist=frames[i-3:i+1]
    from navsim.common.dataclasses import Cameras, SensorConfig
    packet=AgentInput.from_scene_dict_list(hist,roots[0],4,SensorConfig.build_no_sensors())
    packet.cameras=[]
    for j,f in enumerate(hist):
        cameras=Cameras.from_camera_dict(roots[0],f["cams"],[])
        for cam in sensors.get_sensors_at_iteration(j):
            obj=f["cams"][cam.upper()]
            root=next(r for r in roots if (r/obj["data_path"]).is_file())
            # Cameras.from_camera_dict expects every camera key, including disabled cameras.
            loaded=Cameras.from_camera_dict(root,f["cams"],[cam])
            setattr(cameras,cam,getattr(loaded,cam))
        packet.cameras.append(cameras)
    return packet


def packet_for(token,stage,sensors,originals,synthetics):
    if stage=="two":
        with (LOCAL/"data/synthetic-scenes"/synthetics[token]).open("rb") as f:
            raw=SceneReader(f).load()
        if raw["frames"][3]["token"]!=token or raw["scene_metadata"]["num_history_frames"]!=4:
            raise ValueError("Synthetic history mismatch")
        return synthetic_input(raw["scene_metadata"],raw["frames"][:4],LOCAL/"data/synthetic-sensors",sensors)
    log=originals[token]["log"]
    file=next(r/(log+".pkl") for r in (LOCAL/"data/logs",OUT/"data/logs",BASE/"data/logs") if (r/(log+".pkl")).exists())
    frames=load_original(file)
    i=next(j for j,f in enumerate(frames) if f["token"]==token)
    return original_packet(frames,i,sensors,[LOCAL/"data/original-sensors",OUT/"data/images",BASE/"data/images"])


if __name__=="__main__":
    prepare()
