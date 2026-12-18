"""Candidate-specific motion consistency from the four allowed ego observations."""
from functools import lru_cache
from pathlib import Path
import pickle

if __name__ == "__main__":
    # Load the frozen NAVSIM stack first, matching the V2 packet readers.
    import navhard_score as ns
    ns.native()

import numpy as np


DT = .5
NAMES = (
    "dx_rate_0", "dx_rate_1", "dx_rate_2", "dy_rate_0", "dy_rate_1", "dy_rate_2",
    "yaw_rate_0", "yaw_rate_1", "yaw_rate_2",
    "odo_vx_error", "odo_vy_error", "ax_innovation", "ay_innovation",
    "vx_change", "vy_change", "left", "straight", "right", "other",
    "command_changes", "yaw_rate_smoothed",
    "first_dx_error", "first_dy_error", "first_yaw_rate_error",
    "end_speed_change", "longitudinal_acc_error", "mean_yaw_rate_error",
    "lateral_acc_error",
    "along_error_1s", "cross_error_1s", "heading_error_1s",
    "along_error_2s", "cross_error_2s", "heading_error_2s",
    "along_error_4s", "cross_error_4s", "heading_error_4s",
    "command_heading", "command_lateral", "turn_reversal",
)


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def local_poses(poses):
    """Express world poses about the latest rear axle, x forward and y left."""
    yaw = poses[-1, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    diff = poses - poses[-1]
    diff[:, :2] = diff[:, :2] @ np.array([[c, -s], [s, c]])
    diff[:, 2] = wrapped(diff[:, 2])
    return diff


def history_features(poses, dynamics, commands, paths, *, intervals=None):
    """Four 2 Hz poses, body-frame vx/vy/ax/ay, commands, and local proposals.

    The first 21 dimensions are shared by the window. Each of the final 19
    compares one candidate to the observed motion, independently of all others.
    No realized future, map, frame ID, or evaluation stage is consumed here.
    """
    poses, dynamics, commands, paths = [np.asarray(v, dtype=np.float64)
                                       for v in (poses, dynamics, commands, paths)]
    for v, shape in ((poses, (4, 3)), (dynamics, (4, 4)), (commands, (4, 4)), (paths, (25, 8, 3))):
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError(f"Expected finite {shape} input")
    if not np.isin(commands, (0., 1.)).all() or not (commands.sum(axis=1) == 1).all():
        raise ValueError("Expected one active navigation command per observation")

    if intervals is None:
        intervals = np.full(3, DT)
    intervals = np.asarray(intervals, dtype=np.float64)
    if intervals.shape != (3,) or not np.isfinite(intervals).all() or (intervals <= 0.).any():
        raise ValueError("Observation intervals must be three positive durations")
    local = local_poses(poses)
    velocities = np.diff(local[:, :2], axis=0) / intervals[:, None]
    yaw_rates = wrapped(np.diff(local[:, 2])) / intervals
    rate = float(yaw_rates @ np.array([.2, .3, .5]))
    # Each observed velocity and acceleration is local to its own timestamp.
    c, s = np.cos(local[:, 2]), np.sin(local[:, 2])
    def rotate(v):
        return np.column_stack((v[:, 0]*c - v[:, 1]*s, v[:, 0]*s + v[:, 1]*c))
    v = rotate(dynamics[:, :2])
    acc = rotate(dynamics[:, 2:])
    odo_error = velocities[-1] - .5*(v[-1]+v[-2])
    commands_changed = np.count_nonzero(np.diff(np.argmax(commands, axis=1)))
    shared = np.r_[velocities.T.ravel(), yaw_rates, odo_error, acc[-1]-acc[:-1].mean(0),
                   v[-1]-v[0], commands[-1], commands_changed, rate]

    delta = np.diff(np.pad(paths, ((0, 0), (1, 0), (0, 0))), axis=1)
    speed = np.linalg.norm(delta[:, :, :2], axis=-1)/DT
    turn = wrapped(delta[:, :, 2])/DT
    first_error = paths[:, 0, :2] - (DT*v[-1] + .5*DT**2*acc[-1])
    initial_acc = (delta[:, 1, :2] - delta[:, 0, :2]) / DT**2
    motion = np.column_stack((first_error, turn[:, 0]-rate, speed[:, -1]-np.linalg.norm(v[-1]),
                              initial_acc[:, 0]-acc[-1, 0], turn.mean(1)-rate,
                              initial_acc[:, 1]-acc[-1, 1]))

    # Integrate the latest local velocity at the recent constant yaw rate.
    # sinc avoids a discontinuity for zero rotation and very low speeds.
    times = np.array([1., 2., 4.])
    angle = rate*times
    baseline = (v[-1, 0]+1j*v[-1, 1])*times*np.sinc(angle/(2*np.pi))*np.exp(.5j*angle)
    sample = paths[:, [1, 3, 7]]
    residual = (sample[:, :, 0]+1j*sample[:, :, 1]-baseline)*np.exp(-1j*angle)
    errors = np.stack((residual.real, residual.imag, wrapped(sample[:, :, 2]-angle)), axis=-1)
    left, straight, right, _ = commands[-1]
    heading = wrapped(paths[:, -1, 2])
    lateral = paths[:, -1, 1]
    consistency = np.column_stack(((left-right)*heading - straight*np.abs(heading),
                                   (left-right)*lateral - straight*np.abs(lateral),
                                   np.maximum(-turn*rate, 0.).mean(axis=1)))
    result = np.column_stack((np.broadcast_to(shared, (len(paths), 21)), motion,
                              errors.reshape(len(paths), 9), consistency))
    if result.shape != (25, len(NAMES)) or not np.isfinite(result).all():
        raise ValueError("Invalid history features")
    return result


def original_arrays(frames, i):
    if not 3 <= i < len(frames):
        raise IndexError("Four historical frames including the present are required")
    hist = frames[i-3:i+1]
    q = np.asarray([f["ego2global_rotation"] for f in hist], dtype=np.float64)
    norm = np.linalg.norm(q, axis=1)
    if (norm < 1.e-12).any():
        raise ValueError("Invalid quaternion")
    w, x, y, z = (q/norm[:, None]).T
    yaw = np.arctan2(2*(w*z-x*y), 1-2*(y*y+z*z))
    poses = np.column_stack(([f["ego2global_translation"][:2] for f in hist], yaw))
    return poses, [f["ego_dynamic_state"] for f in hist], [f["driving_command"] for f in hist]


def original(frames, i, paths):
    p,v,c = original_arrays(frames, i)
    # AgentInput omits timestamps. Match its fixed sampling and local pose precision.
    return history_features(local_poses(p).astype(np.float32),np.asarray(v,np.float32),c,paths)


def from_packet(packet, paths):
    ego = packet.ego_statuses[-4:]
    return history_features([e.ego_pose for e in ego],
                            [np.r_[e.ego_velocity, e.ego_acceleration] for e in ego],
                            [e.driving_command for e in ego], paths)


def synthetic_arrays(hist):
    ego = [f["ego_status"] for f in hist]
    if not all(e["in_global_frame"] for e in ego):
        raise ValueError("Expected global ego poses in synthetic scene")
    return (np.asarray([e["ego_pose"] for e in ego], dtype=np.float64),
            [np.r_[e["ego_velocity"], e["ego_acceleration"]] for e in ego],
            [e["driving_command"] for e in ego])


def main():
    from peer_rank_paths import LAB, HARD, DEST as V5, read, sha
    from navsim.common.dataclasses import AgentInput, EgoStatus, Scene, SensorConfig
    from types import SimpleNamespace

    dest = LAB/"value70-v3"
    dest.mkdir(exist_ok=True, parents=True)
    source = LAB/"recover70-v2/extra-issued.json"
    rows = read(source)["rows"]
    hard_meta = read(HARD/"original-image-manifest.json")
    regular = read(V5/"regular.json")
    shard = {r["token"]:r for r in read(LAB/"navtest-qinmeng-v1/shard30/predictions.json")}
    synthetic = {r["token"]:r["source"] for p in (HARD/"stage2-cache-sources").glob("*.json")
                 for r in (read(p),)}

    @lru_cache(maxsize=3)
    def logs(path):
        frames = pickle.loads(path.read_bytes())
        return frames, {f["token"]:i for i, f in enumerate(frames)}

    def packet(t, r):
        if r["stage"] == 1:
            with (HARD/"data/synthetic-scenes"/synthetic[t]).open("rb") as stream:
                packed = ns.PortableSceneUnpickler(stream).load()
            hist = packed["frames"][:4]
            assert packed["scene_metadata"]["num_history_frames"] == 4
            # Validate against the actual NAVSIM AgentInput transform without image reads.
            frames = [SimpleNamespace(ego_status=EgoStatus(**f["ego_status"]), cameras=None, lidar=None)
                      for f in hist]
            scene = Scene(scene_metadata=SimpleNamespace(num_history_frames=4), map_api=None, frames=frames)
            return hist, synthetic_arrays(hist), scene.get_agent_input(), "synthetic"
        if r["panel"] == "regular":
            record = regular[t]
            file, i = LAB.parent/record["source"], record["i"]
        elif r["panel"] == "shard":
            record = shard[t]
            file, i = ns.BASE/"data/logs"/(record["log"]+".pkl"), record["index"]
        else:
            name = hard_meta[t]["log"] + ".pkl"
            file = next(d/"data/logs"/name for d in (HARD, LAB, ns.BASE) if (d/"data/logs"/name).exists())
            i = logs(file)[1][t]
        frames = logs(file)[0]
        hist = frames[i-3:i+1]
        packet = AgentInput.from_scene_dict_list(hist, None, 4, SensorConfig.build_no_sensors())
        return hist, original_arrays(frames, i), packet, r["panel"]

    features, checks = [], {}
    for t,r in rows.items():
        hist, (p, v, cmd), expected, panel = packet(t, r)
        assert len(hist) == 4 and hist[-1]["token"] == t
        stamps = np.diff([f["timestamp"] for f in hist])/1.e6
        reference = np.stack([e.ego_pose for e in expected.ego_statuses])
        error = np.abs(local_poses(p)-reference)
        error[:, 2] = np.abs(wrapped(error[:, 2]))
        assert error.max() < 2.e-5
        expected_dynamics = np.stack([np.r_[e.ego_velocity,e.ego_acceleration] for e in expected.ego_statuses])
        np.testing.assert_allclose(v,expected_dynamics,rtol=1.e-6,atol=1.e-6)
        np.testing.assert_array_equal(cmd, [e.driving_command for e in expected.ego_statuses])
        check = checks.setdefault(panel,dict(count=0,max_pose_error=0.,irregular=0))
        check["count"] += 1
        check["irregular"] += int(np.any(np.abs(stamps-DT) > .05))
        check["max_pose_error"] = max(check["max_pose_error"], float(error.max()))
        features.append(from_packet(expected, r["paths"]))
    x = np.stack(features)
    assert x.shape == (708,25,40) and len(rows) == len(set(rows))
    out = dest/"history.npz"
    np.savez_compressed(out,token=np.asarray(list(rows)),x=x)
    ns.write_json(dest/"history.json",dict(data=sha(out),source=sha(Path(__file__)),issued=sha(source),
                  names=NAMES,checks=checks,interval=DT,low=x.min((0,1)).tolist(),high=x.max((0,1)).tolist()))
    print(x.shape, x.min(), x.max(), checks, flush=True)


if __name__ == "__main__":
    main()
