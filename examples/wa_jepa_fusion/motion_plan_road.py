"""Check controller-executed vehicle corners against the static map before selecting a plan."""
import argparse
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import pickle

from score_stable_planner import nav, np
from early_signal_data import digest, read_json, save
from executed_ego import get_pacifica_parameters, log_root, simulate_candidate_bank
from motion_plan_issue import DEST, EXECUTED, RADIUS
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
import shapely


LAYERS = (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION, SemanticMapLayer.CARPARK_AREA)


@lru_cache(maxsize=4)
def city_map(city):
    name = "us-nv-las-vegas-strip" if city == "las_vegas" else city
    return get_maps_api(str(nav.MAPS), nav.MAPS.name, name)


def road_geometry(city, origin, paths):
    """Check each executed corner, using the same map layers and 100 m neighborhood as NAVSIM."""
    car = get_pacifica_parameters()
    x, y, yaw = origin
    heading = np.exp(1j*yaw)
    center = complex(x,y) + heading*car.rear_axle_to_center
    layers = city_map(city).get_proximal_map_objects(Point2D(center.real,center.imag), 100., list(LAYERS))
    polygons = [item.polygon for layer in LAYERS for item in layers[layer]]
    if not polygons:
        raise ValueError(f"No local drivable polygons in {city} at {origin}")
    poses = np.asarray(paths, dtype=float).copy()
    xy = complex(x,y) + heading*(poses[:,:,0] + 1j*poses[:,:,1])
    poses[:,:,0], poses[:,:,1] = xy.real, xy.imag
    poses[:,:,2] += yaw
    corners = state_array_to_coords_array(poses, car)[:,:,:4]
    inside = np.zeros(corners.shape[:-1], dtype=bool)
    for polygon in polygons:
        inside |= shapely.contains_xy(polygon, corners[...,0], corners[...,1])
    union = None
    rows = []
    for pts, mask in zip(corners, inside, strict=True):
        ticks = np.flatnonzero(~mask.all(axis=1))
        max_outside = 0.
        if len(ticks):
            if union is None:
                union = shapely.union_all(polygons)
            max_outside = float(shapely.distance(shapely.points(pts[~mask]),union).max())
        rows.append(dict(first_outside_s=float(ticks[0]/10) if len(ticks) else None,
                         outside_ticks=len(ticks), max_outside_m=max_outside))
    return rows


def select(paths, base, geometry, alerts):
    if not geometry[base]["outside_ticks"]:
        return base, base
    clear = [i for i in range(5) if not geometry[i]["outside_ticks"] and not any(alerts[str(i)]["exact"])]
    native = [i for i in clear if i != 4]
    if native:
        curves = np.asarray([paths[str(i)] for i in range(4)])
        delta = np.square(curves[:,:,:2]-curves[base,:,:2]).sum(axis=2).mean(axis=1)
        choice = min(native, key=lambda i:(delta[i],i))
        return choice, choice
    no_new_target = all(set(a) <= set(b) for a,b in
                        zip(alerts["4"]["motion"],alerts[str(base)]["motion"],strict=True))
    return base, 4 if 4 in clear and no_new_target else base


def issue(original_only):
    source = DEST / ("original-decisions.json" if original_only else "decisions.json")
    files = dict(decisions=source, road_protocol=DEST/"ROAD.md", ego=EXECUTED/"ego.json",
                 alerts=RADIUS/"issued.json", map_index=nav.MAPS/(nav.MAPS.name+".json"))
    if not original_only:
        files["supplement"] = DEST/"extra-banks.json"
    hashes = {k:digest(v) for k,v in files.items()}
    decisions, ego, alerts = (read_json(files[k]) for k in ("decisions","ego","alerts"))
    if alerts["inputs"]["ego"] != hashes["ego"] or decisions["inputs"]["alerts"] != hashes["alerts"]:
        raise ValueError("Geometry, alerts and issued action bank differ")
    grid_index = {(r["group"],r["token"]):r for r in alerts["rows"]}
    executed = {(r["group"],r["token"]):r for r in ego["rows"]}
    extras = {} if original_only else {r["token"]:r for r in read_json(files["supplement"])["rows"]}
    rows, logs, maps = [], {}, {}
    for log, entries in groupby(sorted(decisions["rows"],key=lambda r:(r["log"],r["i"],r["group"])),
                                key=lambda r:r["log"]):
        bank = list(entries)
        file = log_root(bank[0]["group"])/"logs"/(log+".pkl")
        logs[log] = digest(file)
        if logs[log] != ego["raw_logs"][log]:
            raise ValueError("Different OpenScene source log")
        with file.open("rb") as stream:
            frames = pickle.load(stream)
        for r in bank:
            token = r["token"]
            key = (r["group"],token)
            frame = frames[r["i"]]
            own = executed[key]
            if (frame["token"], int(frame["timestamp"]), own["t"]) != (token,r["t"],r["t"]):
                raise ValueError("Misaligned planning origin")
            city = frame["map_location"]
            city_name = "us-nv-las-vegas-strip" if city == "las_vegas" else city
            if city_name not in maps:
                geo, = (nav.MAPS/city_name).glob("*/map.gpkg")
                maps[city_name] = digest(geo)
            curves = own["paths"].copy()
            grids = grid_index[key]["candidates"].copy()
            if len(curves) == 2:
                extra = extras.pop(token)
                if any(r["paths"][str(i)] != extra["paths"][i] for i in range(4)):
                    raise ValueError("Supplemental candidates changed")
                sims = simulate_candidate_bank(frame,extra["paths"])
                np.testing.assert_allclose(sims[0],curves["0"],atol=1e-8,rtol=0)
                for i in (1,2,3):
                    curves[str(i)] = sims[i]
                    grids[str(i)] = extra["alerts"][str(i)]
            geom = road_geometry(city, own["origin_global"], [curves[str(i)] for i in range(5)])
            base = r["indices"]["baseline"]
            native, expanded = select(r["paths"],base,geom,grids)
            rows.append(dict(group=r["group"],token=token,t=r["t"],baseline=base,geometry=geom,
                             indices=dict(road_native=native,road_yield=expanded)))
    if extras or len(rows) != (102 if original_only else 181):
        raise ValueError("Incomplete map screening")
    name = "road-original-decisions.json" if original_only else "road-decisions.json"
    save(DEST/name, dict(source=digest(Path(__file__)),inputs=hashes,maps=maps,logs=logs,rows=rows))
    print(f"Sealed {len(rows)} road checks to {name}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-only",action="store_true")
    issue(parser.parse_args().original_only)
