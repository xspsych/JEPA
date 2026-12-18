"""Run the frozen seed-1 WA-JEPA locally on the official NAVSIM navhard split.

Each pass issues all currently available windows. Repeat after more camera data
arrives. One durable JSON line per token permits concurrent local scoring.
"""
import argparse
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import sys
import time
from unittest.mock import patch

from panel import BASE, OUT, yaml

sys.path.insert(0, str(BASE))
from score_native import np, torch
from navsim.common.dataclasses import AgentInput, Cameras, EgoStatus, Frame, Lidar, Scene, SceneMetadata, SensorConfig
from eval.navsim_agent import WorldModelFeatureBuilder
import run_navtest as native


LOCAL = OUT / "navhard-local-v1"
SPLIT = BASE / "navsim-v2.2/navsim/planning/script/config/common/train_test_split/scene_filter/navhard_two_stage.yaml"
PRESET = BASE / "upstream/configs/wa_jepa_navsim_epdms.yaml"
WEIGHTS = "e1d3be013de7dbaa5a6c30925a0d2f91e6ce1a6b17a75ca73fe01a1abe6d6408"
POLICY = "wa-jepa-navsim-epdms-seed1-tf32"


def valid_poses(poses):
    array = np.asarray(poses, dtype=np.float32)
    return array.shape == (8, 3) and np.isfinite(array).all()


@contextmanager
def writer_lock(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def resume(path, expected, identity):
    done = {}
    with path.open("a+b") as stream:
        stream.seek(0)
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # An interrupted final write was never released to the scorer.
                stream.truncate(offset)
                break
            row = json.loads(line)
            token = row["token"]
            if (row["identity"] != identity or token not in expected or token in done
                    or row["interval_length"] != 0.5 or not valid_poses(row["poses"])):
                raise ValueError(f"Conflicting prediction in {path}: {token}")
            done[token] = row["poses"]
    return done


@dataclass(frozen=True)
class Window:
    file: Path
    original_start: int | None
    images: tuple

    def read(self, roots, sensors):
        root = next((p for p in roots if all((p / img).is_file() for img in self.images)), None)
        if root is None:
            return None
        if self.original_start is not None:
            history = load_original(self.file)[self.original_start:self.original_start + 4]
            return AgentInput.from_scene_dict_list(history, root, 4, sensors)
        with self.file.open("rb") as stream:
            item = SceneReader(stream).load()
        return synthetic_input(item["scene_metadata"], item["frames"][:4], root, sensors)


@lru_cache(maxsize=1)
def load_original(file):
    with file.open("rb") as stream:
        return pickle.load(stream)


def original_windows(logs, expected, settings, cameras, indexed):
    for name in settings["log_names"]:
        file = next((root / (name + ".pkl") for root in logs if (root / (name + ".pkl")).is_file()), None)
        if file is None or file in indexed:
            continue
        frames = load_original(file)
        for index in range(3, len(frames) - settings["num_future_frames"]):
            current = frames[index]
            token = current["token"]
            if token not in expected or not current["roadblock_ids"]:
                continue
            history = frames[index-3:index+1]
            images = tuple(f["cams"][name]["data_path"] for f in history for name in cameras)
            yield token, Window(file, index - 3, images)
        indexed.add(file)


def synthetic_input(metadata, history, root, sensor_config):
    # Same ego normalization and camera loader as Scene.load_from_disk(...).get_agent_input().
    # Construct only history frames so that the adapter never opens future images or maps.
    scene_frames = []
    for index, frame in enumerate(history):
        cameras = Cameras.from_camera_dict(root, frame["camera_dict"], sensor_config.get_sensors_at_iteration(index))
        scene_frames.append(Frame(token=frame["token"], timestamp=frame["timestamp"],
                                  roadblock_ids=[], traffic_lights=[], annotations=None,
                                  ego_status=EgoStatus(**frame["ego_status"]), lidar=Lidar(), cameras=cameras))
    return Scene(scene_metadata=SceneMetadata(**metadata), map_api=None, frames=scene_frames).get_agent_input()


class SceneReader(pickle.Unpickler):
    def find_class(self, module, name):
        if os.name == "nt" and (module, name) == ("pathlib", "PosixPath"):
            return PurePosixPath
        return super().find_class(module, name)


def synthetic_windows(scene_root, expected, cameras, indexed):
    for file in sorted(scene_root.glob("*.pkl")):
        if file in indexed:
            continue
        with file.open("rb") as stream:
            raw = SceneReader(stream).load()
        metadata = raw["scene_metadata"]
        token = metadata["initial_token"]
        indexed.add(file)
        if token not in expected:
            continue
        count = metadata["num_history_frames"]
        history = raw["frames"][:count]
        if count != 4 or len(history) != count or history[-1]["token"] != token:
            raise ValueError(f"Unexpected synthetic history for {token}")
        camera_lookup = {name.upper(): name for name in history[0]["camera_dict"]}
        names = [camera_lookup[name] for name in cameras]
        images = tuple(f["camera_dict"][name]["data_path"] for f in history for name in names)
        yield token, Window(file, None, images)


@lru_cache(maxsize=1)
def frozen_model():
    net, info = native.load_model()
    if info["checkpoint_sha256"] != WEIGHTS or net.flow_inference_seed != 1:
        raise RuntimeError("Unexpected model weights or flow seed")
    return net


def model_features(builder, agent_input):
    return {k: v.unsqueeze(0).cuda() for k, v in builder.compute_features(agent_input).items()}


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    temp.replace(path)


def make_bank(features, sealed):
    net = frozen_model()
    if net.flow_inference_seed != 1:
        raise RuntimeError("Incorrect starting seed for auxiliary bank")
    first = net.predict_future_scene_for_visualization(features, include_teacher=False)
    seed1 = first["pred_traj"][0].float().cpu().numpy()
    if not np.array_equal(seed1, np.asarray(sealed, dtype=np.float32)):
        raise RuntimeError("Auxiliary seed 1 differs from the sealed baseline")
    return complete_bank(features, seed1.tolist(), first["context_scene"])


def complete_bank(features, seed1, context):
    net = frozen_model()
    paths = [seed1]
    try:
        with patch.object(net, "_encode_scene_context", return_value=context):
            for seed in (2, 3, 4):
                net.flow_inference_seed = seed
                poses = net.predict_trajectory(features)[0].float().cpu().numpy()
                if not valid_poses(poses):
                    raise ValueError(f"Invalid auxiliary seed {seed}")
                paths.append(poses.tolist())
    finally:
        net.flow_inference_seed = 1
    return paths


def equal_float32(left, right):
    a, b = np.asarray(left, dtype=np.float32), np.asarray(right, dtype=np.float32)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


class RecentContexts:
    """Cache the original context tensor from the actual signed seed-1 forward, on CPU."""

    def __init__(self, capacity, out, identity):
        self.capacity = capacity
        self.out = out
        self.identity = identity
        self.entries = OrderedDict()
        self.baseline_check = None
        self.banks_verified = False

    def predict(self, token, features):
        net = frozen_model()
        if not self.capacity:
            return net.predict_trajectory(features)[0].float().cpu().numpy()
        encode = net._encode_scene_context
        captured = []

        def capture(*args, **kwargs):
            context = encode(*args, **kwargs)
            captured.append(context)
            return context

        with patch.object(net, "_encode_scene_context", new=capture):
            poses = net.predict_trajectory(features)[0].float().cpu().numpy()
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one scene encoding")
        if self.baseline_check is None:
            baseline = net.predict_trajectory(features)[0].float().cpu().numpy()
            same = equal_float32(poses, baseline)
            self.baseline_check = dict(token=token, bit_identical=same)
            if not same:
                atomic_json(self.out, dict(identity=self.identity, enabled=False, baseline=self.baseline_check))
                self.capacity = 0
                return baseline
        self.entries[token] = (poses.copy(), captured[0].detach().cpu())
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return poses

    def bank(self, token, features, sealed):
        entry = self.entries.pop(token, None)
        if entry is None:
            return make_bank(features, sealed), "replayed_seed1"
        seed1, context = entry
        if not equal_float32(sealed, seed1):
            raise RuntimeError(f"Cached seed 1 differs from sealed token {token}")
        start = time.perf_counter()
        paths = complete_bank(features, seed1.tolist(), context.to(features["history_images"].device))
        cached_s = time.perf_counter() - start
        if not self.banks_verified:
            start = time.perf_counter()
            reference = make_bank(features, sealed)
            per_seed = [equal_float32(a, b) for a, b in zip(paths, reference)]
            self.banks_verified = all(per_seed)
            atomic_json(self.out, dict(identity=self.identity, enabled=self.banks_verified, baseline=self.baseline_check,
                        token=token, bit_identical_per_seed=per_seed, seeds=[1, 2, 3, 4], cpu_cache_slots=self.capacity,
                        context_shape=list(context.shape), context_dtype=str(context.dtype),
                        bytes_per_entry=context.numel()*context.element_size(), cached_bank_seconds=cached_s,
                        strict_bank_seconds=time.perf_counter()-start))
            if not self.banks_verified:
                self.entries.clear()
                self.capacity = 0
                return reference, "replayed_seed1"
        return paths, "cached_seed1_context"


def service_banks(args, windows, done, expected, builder, sensor_config, identity, contexts, limit=None):
    if not args.road_aux:
        return True
    base = args.out / "road-aux"
    banks = base / "banks"
    banks.mkdir(parents=True, exist_ok=True)
    requests = sorted((base / "requests").glob("*.json"))
    unresolved = False
    generated = 0
    for file in requests:
        request = json.loads(file.read_bytes())
        stage, token = request["stage"], request["token"]
        if stage not in expected or token not in expected[stage] or file.stem != token:
            raise ValueError(f"Invalid auxiliary bank request: {file}")
        dest = banks / file.name
        if dest.exists():
            item = json.loads(dest.read_bytes())
            if (item["identity"] != identity or item["token"] != token or item["stage"] != stage
                    or item["paths"][0] != done[stage].get(token) or len(item["paths"]) != 4
                    or not all(valid_poses(p) for p in item["paths"])):
                raise ValueError(f"Inconsistent auxiliary bank: {dest}")
            continue
        if token not in done[stage] or token not in windows[stage] or (limit and generated >= limit):
            unresolved = True
            continue
        roots = args.original_sensors if stage == "one" else args.synthetic_sensors
        inputs = windows[stage][token].read(roots, sensor_config)
        if inputs is None:
            unresolved = True
            continue
        paths, source = contexts.bank(token, model_features(builder, inputs), done[stage][token])
        atomic_json(dest, dict(token=token, stage=stage, identity=identity, seeds=[1, 2, 3, 4],
                              paths=paths, context_source=source))
        generated += 1
        print(f"Sealed auxiliary bank {stage} {token}", flush=True)
    seal = base / "requests-complete.json"
    if not seal.is_file() or unresolved:
        return False
    count = json.loads(seal.read_bytes()).get("request_count")
    return count is None or count == len(requests)


def run(args):
    settings = yaml.safe_load(SPLIT.read_text())
    config = yaml.safe_load(PRESET.read_text())
    data = config["data"]
    names = data["camera_names"]
    cameras = [name.upper() for name in names]
    sensor_config = SensorConfig.build_no_sensors()
    for name in names:
        setattr(sensor_config, name, list(range(4)))
    builder = WorldModelFeatureBuilder((data["frame_height"], data["frame_width"]),
                                       data["num_history_image_frames"], data["num_history_trajectory_steps"], names)
    expected = {"one": set(settings["tokens"]), "two": set(settings["reactive_synthetic_initial_tokens"])}
    if list(map(len, expected.values())) != [450, 5462] or expected["one"] & expected["two"]:
        raise ValueError("Unexpected navhard split")
    mapping = yaml.safe_load((SPLIT.parent.parent / SPLIT.name).read_text())["reactive_all_mapping"]
    group_of = {t: (index, first, second) for index, (first, second, pairs) in enumerate(mapping)
                for pair in pairs for t in pair}
    if len(mapping) != 225 or group_of.keys() != expected["two"]:
        raise ValueError("Unexpected two-stage pairing")
    contract = dict(policy=POLICY, seed=config["model"]["flow_inference_seed"], checkpoint_sha256=WEIGHTS,
                    preset_sha256=hashlib.sha256(PRESET.read_bytes()).hexdigest(),
                    split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest(), tf32=config["tf32"])
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = config["tf32"]
    torch.backends.cudnn.allow_tf32 = config["tf32"]
    paths = {s: args.out / f"stage_{s}.jsonl" for s in expected}
    with writer_lock(args.out / "inference.lock"), torch.inference_mode():
        done = {stage: resume(path, expected[stage], identity) for stage, path in paths.items()}
        manifest = args.out / "inference_contract.json"
        if manifest.exists() and json.loads(manifest.read_text()) != contract:
            raise RuntimeError("Incompatible inference contract")
        if not manifest.exists():
            temp = manifest.with_suffix(".tmp")
            temp.write_text(json.dumps(contract, indent=2), encoding="utf8")
            temp.replace(manifest)
        issued = 0
        contexts = RecentContexts(args.context_cache, args.out / "context_reuse_verification.json", identity)
        windows = {s: {} for s in args.stages}
        indexed = {s: set() for s in args.stages}
        while True:
            issued_before_scan = issued
            for stage in args.stages:
                if len(windows[stage]) < len(expected[stage]):
                    if stage == "one":
                        new = original_windows(args.original_logs, expected[stage], settings, cameras, indexed[stage])
                    else:
                        new = synthetic_windows(args.synthetic_scenes, expected[stage], cameras, indexed[stage])
                    for token, window in new:
                        if token in windows[stage]:
                            raise ValueError(f"Duplicate source for {token}")
                        windows[stage][token] = window
                roots = args.original_sensors if stage == "one" else args.synthetic_sensors
                pending = [token for token in windows[stage] if token not in done[stage]]
                if stage == "two":
                    def group_order(token):
                        group, first, second = group_of[token]
                        return (first not in done["one"] or second not in done["one"], group)
                    pending.sort(key=group_order)
                stage_start = issued
                with paths[stage].open("ab") as stream:
                    for token in pending:
                        agent_input = windows[stage][token].read(roots, sensor_config)
                        if agent_input is None:
                            continue
                        net = frozen_model()
                        if net.flow_inference_seed != 1:
                            raise RuntimeError("Baseline requires seed 1")
                        start = time.perf_counter()
                        feat = model_features(builder, agent_input)
                        poses = contexts.predict(token, feat)
                        if not valid_poses(poses):
                            raise ValueError(f"Invalid prediction {token}")
                        row = dict(token=token, poses=poses.tolist(), interval_length=.5, stage=stage,
                                   policy=POLICY, identity=identity, forward_seconds=time.perf_counter()-start)
                        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                        done[stage][token] = row["poses"]
                        issued += 1
                        if issued == 1 or issued % 10 == 0:
                            print(f"Stage {stage} {len(done[stage])}/{len(expected[stage])} {token} "
                                  f"{row['forward_seconds']:.2f}s", flush=True)
                        if args.limit and issued >= args.limit:
                            return
                        if args.road_aux and issued % 12 == 0:
                            service_banks(args, windows, done, expected, builder, sensor_config, identity, contexts, limit=4)
                        if args.follow and issued - stage_start >= 48:
                            break
            banks_complete = service_banks(args, windows, done, expected, builder, sensor_config, identity, contexts)
            print("Local agent predictions:", {s: len(t) for s, t in done.items()}, flush=True)
            if not args.follow or (banks_complete and all(done[s].keys() == expected[s] for s in args.stages)):
                return
            if issued == issued_before_scan:
                time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-logs", type=Path, nargs="+", default=[LOCAL/"data/logs", OUT/"data/logs", BASE/"data/logs"])
    parser.add_argument("--original-sensors", type=Path, nargs="+",
                        default=[LOCAL/"data/original-sensors", OUT/"data/images", BASE/"data/images"])
    parser.add_argument("--synthetic-scenes", type=Path, default=LOCAL/"data/synthetic-scenes")
    parser.add_argument("--synthetic-sensors", type=Path, nargs="+", default=[LOCAL/"data/synthetic-sensors"])
    parser.add_argument("--stages", nargs="+", choices=["one", "two"], default=["one", "two"])
    parser.add_argument("--out", type=Path, default=LOCAL)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--follow", action="store_true", help="Keep the GPU model in memory and scan until all requested tokens complete.")
    parser.add_argument("--road-aux", action="store_true", help="Fulfil local auxiliary branch requests alongside baseline inference.")
    parser.add_argument("--context-cache", type=int, choices=range(65), default=0, metavar="0..64",
                        help="Reuse recent seed-1 contexts after a bitwise four-branch equivalence check.")
    run(parser.parse_args())
