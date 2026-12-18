"""Simulate signed WA-JEPA references from the observed rear-axle state, with no future frames."""
import argparse
from collections import Counter
from pathlib import Path
import pickle

from score_stable_planner import BASE, OUT, nav, np
from early_signal_data import digest, read_json, save
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from pyquaternion import Quaternion


DEST = OUT / "executed-scene-v1"
ARCHIVED = OUT / "actor-native-v1"
EGO_FIELDS = ("timestamp", "ego2global_translation", "ego2global_rotation", "ego_dynamic_state")


def ego_origin(current_ego):
    """Official OpenScene global rear-axle x, y (metres) and yaw (radians)."""
    xy = np.asarray(current_ego["ego2global_translation"], dtype=float)[:2]
    q = np.asarray(current_ego["ego2global_rotation"], dtype=float)
    if xy.shape != (2,) or q.shape != (4,) or not np.isfinite(np.r_[xy, q]).all() or np.linalg.norm(q) == 0:
        raise ValueError("Invalid ego translation or quaternion")
    return np.array([*xy, Quaternion(*q).yaw_pitch_roll[0]])


def local_poses(global_poses, origin):
    pose = np.asarray(global_poses, dtype=float)
    xy = pose[..., :2] - origin[:2]
    c, s = np.cos(origin[2]), np.sin(origin[2])
    angle = pose[..., 2] - origin[2]
    return np.stack([c*xy[..., 0] + s*xy[..., 1], -s*xy[..., 0] + c*xy[..., 1],
                     np.arctan2(np.sin(angle), np.cos(angle))], axis=-1)


def simulate_candidate_bank(current_ego, paths):
    """Map N×8×3 half-second relative reference poses to N×41×3 executed ego poses.

    Output uses the initial rear axle as origin, x forwards, y left and yaw CCW.
    Returned tick 0 is now, tick 40 is four seconds. The hull extends from the
    rear axle by front_length forward, rear_length backwards and width/2 per side.
    Only the raw current OpenScene timestamp, translation, quaternion and four
    ego dynamics values (vx, vy, ax, ay) are needed. No traffic or map is read.
    """
    curves = np.asarray(paths, dtype=np.float64)
    if curves.ndim != 3 or curves.shape[1:] != (8, 3) or not len(curves) or not np.isfinite(curves).all():
        raise ValueError("Expected one or more finite eight-point [x,y,yaw] reference paths")
    origin = ego_origin(current_ego)
    dynamics = np.asarray(current_ego["ego_dynamic_state"], dtype=np.float32)
    if dynamics.shape != (4,) or not np.isfinite(dynamics).all():
        raise ValueError("Expected finite current [vx,vy,ax,ay]")
    initial = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(*origin), rear_axle_velocity_2d=StateVector2D(*dynamics[:2]),
        rear_axle_acceleration_2d=StateVector2D(*dynamics[2:]), tire_steering_angle=0.0,
        vehicle_parameters=get_pacifica_parameters(), time_point=TimePoint(int(current_ego["timestamp"])))
    ticks = nav.TrajectorySampling(num_poses=40, interval_length=0.1)
    knots = nav.TrajectorySampling(num_poses=8, interval_length=0.5)
    proposals = [get_trajectory_as_array(transform_trajectory(nav.Trajectory(path, knots), initial),
                                        ticks, initial.time_point) for path in curves]
    simulator = nav.PDMSimulator(ticks)
    executed = simulator.simulate_proposals(np.stack(proposals), initial)
    if not np.isfinite(executed).all():
        raise ValueError("Controller returned non-finite states")
    return local_poses(executed[:, :, :3], origin)


def archived_rows():
    main = read_json(ARCHIVED / "forecasts.json")["rows"]
    extra = [dict(row, group="extended") for row in read_json(ARCHIVED / "extended/signed.json")["rows"]]
    return main + extra


def candidate_paths(row):
    return {**dict(enumerate(row["paths"])), 4: row["yield_path"]}


def log_root(group):
    return (BASE if group == "extended" else OUT) / "data"


def issue():
    rows = []
    active = None
    raw_logs = {}
    for row in sorted(archived_rows(), key=lambda r: (r["log"], r["i"], r["group"])):
        path = log_root(row["group"])/"logs"/(row["log"]+".pkl")
        if active != path:
            with path.open("rb") as source:
                frames = pickle.load(source)
            raw_logs[path.stem] = digest(path)
            active = path
        frame = frames[row["i"]]
        if (frame["token"], frame["timestamp"]) != (row["token"], row["t"]):
            raise ValueError("Archived path cutoff does not match OpenScene")
        current = {k: frame[k] for k in EGO_FIELDS}
        bank = candidate_paths(row)
        result = simulate_candidate_bank(current, list(bank.values()))
        rows.append(dict(**{k:row[k] for k in ("group","token","log","drive","i","t")},
                         origin_global=ego_origin(current).tolist(),
                         paths={str(k):poses.tolist() for k,poses in zip(bank,result,strict=True)}))
    car = get_pacifica_parameters()
    DEST.mkdir(parents=True, exist_ok=True)
    save(DEST/"ego.json", dict(
        schema="executed-ego-v1", times_s=[k/10 for k in range(41)],
        coordinate_system="Signed origin rear axle; x forward, y left (m), heading CCW (rad)",
        vehicle={k:float(getattr(car,k)) for k in ("front_length","rear_length","width")},
        raw_logs=raw_logs, script=digest(Path(__file__)),
        sources={name:digest(ARCHIVED/name) for name in ("forecasts.json","extended/signed.json")},
        rows=rows))
    print(f"Issued {len(rows)} banks, {sum(len(r['paths']) for r in rows)} candidate executions.",flush=True)


def verify():
    """Open the independently scored caches and raw native replay only after signing."""
    from score_stable_planner import Replay
    sealed = read_json(DEST/"ego.json")
    if sealed["script"] != digest(Path(__file__)):
        raise ValueError("Executed trajectory producer changed")
    source = {(r["group"],r["token"]):r for r in archived_rows()}
    examples = {}
    for r in sealed["rows"]:
        examples.setdefault(r["group"],r["token"])
    max_xy = max_yaw = 0.
    counts = Counter()
    replays = {}
    for r in sealed["rows"]:
        group,token = r["group"],r["token"]
        references = candidate_paths(source[group,token])
        states = {}
        if group in ("shadow15","shadow19","final"):
            with np.load(OUT/"outcomes"/group/(token+".npz")) as receipt:
                states.update(enumerate(receipt["states"]))
            counts["archived_native_candidates"] += len(states)
        if token == examples[group] or (group=="shadow15" and token=="REPLACE_WITH_LOCAL_CONTROL_ID"):
            root = log_root(group)
            if root not in replays:
                replays[root] = Replay(root)
            replay = replays[root].score_origin(r["log"],r["drive"],r["i"],token,r["t"],references)
            states.update({k:res.ego_simulated_states.iloc[0] for k,res in replay.items()})
            counts["fresh_official_replay_candidates"] += len(replay)
        counts["distinct_verified_candidates"] += len(states)
        for k,official in states.items():
            reference = local_poses(official[:, :3], np.asarray(r["origin_global"]))
            diff = np.asarray(r["paths"][str(k)]) - reference
            xy = float(np.max(np.linalg.norm(diff[:, :2],axis=1)))
            yaw = float(np.max(abs(np.arctan2(np.sin(diff[:,2]),np.cos(diff[:,2])))))
            if xy > 1e-6 or yaw > 1e-7:
                raise ValueError(f"Execution mismatch {group}/{token}/{k}: {xy} m, {yaw} rad")
            max_xy, max_yaw = max(max_xy,xy), max(max_yaw,yaw)
    save(DEST/"ego-verification.json",dict(ego=digest(DEST/"ego.json"), counts=counts,
        example_tokens=examples, max_xy_error_m=max_xy, max_yaw_error_rad=max_yaw))
    print(dict(counts), max_xy, max_yaw,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("issue","verify"))
    {"issue": issue, "verify": verify}[parser.parse_args().stage]()
