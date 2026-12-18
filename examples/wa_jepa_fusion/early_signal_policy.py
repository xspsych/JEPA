"""Separate map-based red-light recognition from a longitudinal braking request."""
from functools import lru_cache
from math import cos, hypot, sin
from pathlib import Path

from score_stable_planner import nav
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from shapely.affinity import affine_transform
from shapely.geometry import box
from early_signal_data import DEST, digest, read_json, save


class SignalMap:
    def __init__(self, city):
        self.maps = get_maps_api(str(nav.MAPS), nav.MAPS.name,
                                 "us-nv-las-vegas-strip" if city == "las_vegas" else city)

    @lru_cache(maxsize=8192)
    def get(self, connector):
        obj = self.maps.get_map_object(str(connector), SemanticMapLayer.LANE_CONNECTOR)
        if obj is None:
            return None
        lines = [line.polygon for line in obj.stop_lines] if obj.has_traffic_lights() else []
        return str(obj.get_roadblock_id()), obj.polygon, lines


def in_corridor(polygon, transform, body, ahead, front):
    local = affine_transform(polygon, transform)
    if local.intersects(body):
        return None
    overlap = local.intersection(ahead)
    return None if overlap.is_empty else max(0., overlap.bounds[0] - front)


def red_target(frame, speed, maps, vehicle):
    x, y = frame["xy"]
    c, s = cos(frame["yaw"]), sin(frame["yaw"])
    transform = [c, s, -s, c, -c*x-s*y, s*x-c*y]
    front, rear, half = vehicle.front_length, vehicle.rear_length, vehicle.width/2
    body = box(-rear, -half, front, half)
    ahead = box(front, -half, front+4*speed, half)
    route = set(frame["route"])
    candidates = []
    for connector, red in frame["lights"]:
        if not red:
            continue
        obj = maps.get(connector)
        if obj is None or obj[0] not in route:
            continue
        entry = in_corridor(obj[1], transform, body, ahead, front)
        if entry is None:
            continue
        distances = [d for line in obj[2] if (d := in_corridor(line, transform, body, ahead, front)) is not None]
        boundary = min([entry, *distances])
        candidates.append((max(0., boundary-1.), connector))
    return min(candidates) if candidates else None


def issue_log(frames, maps):
    vehicle = get_pacifica_parameters()
    previous = None
    last_connector = None
    published = []
    for i, f in enumerate(frames):
        row = dict(i=i, t=f["t"], token=f["token"], detection=None, warning=None,
                   intervene=None, baseline=None, distance_m=None, required_decel_mps2=None)
        connector = None
        if previous is not None and .4 < (dt := (f["t"]-previous["t"])/1e6) < .55 and f["route"]:
            speed = hypot(f["xy"][0]-previous["xy"][0], f["xy"][1]-previous["xy"][1])/dt
            target = red_target(f, speed, maps, vehicle) if speed >= 1 else None
            if target is not None:
                distance, connector = target
                needed = speed**2/(2*distance) if distance > 0 else None
                row.update(detection=connector, distance_m=distance, required_decel_mps2=needed)
                if f["a"] <= -1:
                    row["baseline"] = connector
                if connector == last_connector and set(f["route"]) == set(previous["route"]):
                    row["warning"] = connector
                    if needed is None or needed >= 1.5:
                        row["intervene"] = connector
        last_connector, previous = connector, f
        published.append(row)
    return published


def run():
    manifest = read_json(DEST/"manifest.json")
    selection = read_json(DEST/"selection.json")
    if (manifest["selection"] != digest(DEST/"selection.json")
            or selection["protocol"] != digest(DEST/"PROTOCOL.md")):
        raise ValueError("Registration changed")
    maps = {}
    logs = {}
    for log, receipt in manifest["logs"].items():
        path = DEST/"frames"/(log+".json")
        if digest(path) != receipt["hash"]:
            raise ValueError("Frame data changed")
        data = read_json(path)
        if data["city"] not in maps:
            maps[data["city"]] = SignalMap(data["city"])
        logs[log] = issue_log(data["frames"], maps[data["city"]])
    save(DEST/"signed.json", dict(bindings=dict(protocol=selection["protocol"], manifest=digest(DEST/"manifest.json"),
         policy=digest(Path(__file__)), labels=digest(Path(__file__).with_name("early_signal_labels.py"))), logs=logs))
    print("Issued", sum(map(len, logs.values())), "decisions across", len(logs), "drives", flush=True)


if __name__ == "__main__":
    run()
