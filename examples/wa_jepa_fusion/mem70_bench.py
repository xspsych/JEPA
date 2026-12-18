"""Single-thread CPU cost of the memory and readout stages after upstream perception."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from itertools import permutations
import json
from pathlib import Path
import platform
from time import perf_counter_ns
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from mem70_cache import BASE, MARGIN, OUT, load, read, sha, sm
from qinmeng_worldmodel import memory_world as mw


ARMS = ("B8_static", "B8_memory", "B8_history", "C8_memory")
WARM = 6
REPEATS = 3
SEED = 20261214
STAGES = ("prepare", "update", "query", "normalize_design", "readout", "probability_mean")
DEST = OUT / "bench.json"


def cpu_name():
    if os.name == "nt":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0]
    return platform.processor()


def select_tokens():
    timefile = MARGIN / "latency.json"
    assert read(MARGIN / "MANIFEST.json")["hashes"][timefile.name] == sha(timefile)
    trials = read(timefile)["trials"]
    tokens = [r["token"] for r in trials["B8_20"]]
    assert all(tokens == [r["token"] for r in group] for group in trials.values())
    assert len(set(tokens)) == len(tokens) == 48
    stage = {}
    for file in ("issued.json", "panel/issued.json"):
        assert sha(BASE / file) == read(BASE / "signatures.json")[file]
        for t, r in read(BASE / file)["rows"].items():
            if r["panel"] == "hard":
                stage[t] = r["stage"]
    assert len(stage) == 844 and sum(stage[t] == 0 for t in tokens) == 24
    assert all(stage[r["token"]] == r["stage"] for r in trials["B8_20"])
    with load(OUT / "cache.npz") as z:
        ok = {t for t, valid in zip(z["token"], z["complete"], strict=True) if valid}
    assert set(tokens) <= ok
    warm = [t for t in stage if t in ok and t not in tokens][:WARM]
    assert len(warm) == WARM
    return warm + tokens, stage


def gather(path, keys, tokens):
    with load(path) as z:
        ids = {t: i for i, t in enumerate(z["token"])}
        assert len(ids) == len(z["token"])
        ix = [ids[t] for t in tokens]
        return {k: z[k][ix] for k in keys}


def networks(locked, width):
    assert list(mw.SEEDS) == locked["seeds"]
    models = {}
    for arm in ARMS:
        models[arm] = []
        for seed, record in zip(mw.SEEDS, locked["records"][arm], strict=True):
            path = OUT / "models" / f"{arm}_{seed}.pt"
            assert path.name == record["path"] and sha(path) == record["sha"]
            model = mw.Readout(width)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models[arm].append(model.eval().requires_grad_(False))
    return models


def stats(values):
    return dict(zip(("median", "p95"), np.percentile(values, [50, 95]).tolist()))


def replay(packet, arm, params, models, zeros):
    camera, ego, initial, first, det, time, corners, paths, road = packet
    mode = arm.split("_")[1]
    t0 = perf_counter_ns()
    scene = np.concatenate((ego, camera.reshape(4, -1)), axis=1)
    data = dict(zeros, prior=initial.reshape(1, 128), current=scene[-1:],
                action=np.concatenate((paths, first.reshape(1, 25, 24)), axis=2))
    data[arm[:2]] = road
    if mode == "history":
        data["past"] = np.concatenate((scene[:3].ravel(), det[:3].ravel(), time[:3]))[None].astype(np.float32)
    t1 = perf_counter_ns()
    snapshot = sm.update(None, det[-1], time[-1], scene[-1], scene[-1, 4:6])
    state = None
    if mode != "static":
        for j in range(4):
            state = sm.update(state, det[j], time[j], scene[j], scene[j, 4:6])
        data["ema"] = (state.ema - scene[-1])[None].astype(np.float32)
    t2 = perf_counter_ns()
    data["static"] = sm.query(snapshot.tracks[None], corners)
    if state is not None:
        data["dynamic"] = sm.query(state.tracks[None], corners)
    t3 = perf_counter_ns()
    design = mw.design(mw.normalize(data, params), arm, np.array([0]))
    tensors = tuple(torch.from_numpy(v) for v in design)
    t4 = perf_counter_ns()
    logits = [model(*tensors) for model in models]
    t5 = perf_counter_ns()
    pred = np.stack([mw.predict(a).numpy() for a in logits]).astype(float).mean(0)
    t6 = perf_counter_ns()
    elapsed = np.diff([t0, t1, t2, t3, t4, t5, t6]) * 1.e-6
    timing = dict(total_ms=(t6 - t0) * 1.e-6, stage_ms=dict(zip(STAGES, elapsed.tolist())))
    return pred, timing, data, state


@torch.inference_mode()
def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    if not (OUT / "locked.json").exists():
        raise RuntimeError("Wait until all readouts and thresholds are locked")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    locked = read(OUT / "locked.json")
    files = [OUT / f for f in ("norm.npz", "cache.npz", "cache.json")]
    files.extend([Path(mw.__file__), Path(__file__).with_name("mem70_train.py"),
                  Path(__file__).with_name("mem70_cache.py")])
    def rel(f):
        return Path(os.path.relpath(f, OUT)).as_posix()
    assert all(sha(p) == locked["refs"][rel(p)] for p in files)
    assert sha(Path(sm.__file__)) == read(OUT / "cache.json")["refs"][rel(Path(sm.__file__))]
    files.extend([OUT / k for k in ("locked.json", "objects.npz", "panel.npz")])
    files.extend([Path(sm.__file__), MARGIN / "eval_poses.npz", MARGIN / "latency.json",
                  BASE / "signatures.json"])
    refs = {rel(f): sha(f) for f in files}
    tokens, stage = select_tokens()
    cached = gather(OUT / "cache.npz", (*mw.FIELDS, "tracks"), tokens)
    panel = gather(OUT / "panel.npz", ("camera", "ego", "initial", "first"), tokens)
    objects = gather(OUT / "objects.npz", ("objects", "time"), tokens)
    corners = gather(MARGIN / "eval_poses.npz", ("xy",), tokens)["xy"][:, :, 10::10]
    with np.load(OUT / "norm.npz", allow_pickle=False) as z:
        params = dict(z)
    normalized = mw.normalize(cached, params)
    zeros = {k: np.zeros_like(cached[k][:1]) for k in mw.FIELDS}
    models = networks(locked, sum(cached[k].shape[1] for k in mw.FIELDS[:4]))
    ref = {}
    for arm in ARMS:
        batch = mw.design(normalized, arm, np.arange(len(tokens)))
        x = tuple(torch.from_numpy(v) for v in batch)
        ref[arm] = np.stack([mw.predict(net(*x)).numpy() for net in models[arm]]).astype(float).mean(0)
    rng = np.random.default_rng(SEED)
    orders = list(permutations(ARMS))
    records = {arm: [] for arm in ARMS}
    errors = {arm: 0. for arm in ARMS}
    checked = set()
    for rep in range(REPEATS):
        # Over each 48-window pass use every possible ordering twice.
        schedule = [orders[j] for _ in range(2) for j in rng.permutation(len(orders))]
        start = WARM
        if not rep:
            schedule = orders[:WARM] + schedule
            start = 0
        for i, order in enumerate(schedule, start):
            window = slice(i, i+1)
            inputs = (panel["camera"][i], panel["ego"][i], panel["initial"][i], panel["first"][i],
                      objects["objects"][i], objects["time"][i], corners[window], cached["action"][window, :, :24])
            for pos, arm in enumerate(order):
                pred, timing, fields, state = replay((*inputs, cached[arm[:2]][window]), arm, params, models[arm], zeros)
                if i < WARM:
                    continue
                diff = float(np.max(np.abs(pred[0] - ref[arm][i])))
                assert diff < 1.e-5, (arm, tokens[i], diff)
                errors[arm] = max(errors[arm], diff)
                if not rep and arm == "B8_history":
                    assert state is not None
                    np.testing.assert_array_equal(state.tracks.astype(np.float32), cached["tracks"][i])
                    for k in ("prior", "current", "ema", "past", "action", "static", "dynamic"):
                        np.testing.assert_array_equal(fields[k], cached[k][window], strict=True)
                    checked.add(tokens[i])
                records[arm].append(dict(token=tokens[i], stage=stage[tokens[i]], repeat=rep, position=pos, **timing))
    assert checked == set(tokens[WARM:])
    summary, times = {}, {}
    for arm, runs in records.items():
        assert len(runs) == REPEATS * 48
        assert [r["token"] for r in runs] == tokens[WARM:] * REPEATS
        times[arm] = np.array([r["total_ms"] for r in runs])
        summary[arm] = dict(total_ms=stats(times[arm]), max_abs_probability_error=errors[arm],
                            stage_ms={k: stats([r["stage_ms"][k] for r in runs]) for k in STAGES},
                            updates=1 if arm.endswith("static") else 5,
                            queries=1 if arm.endswith("static") else 2,
                            parameters_per_seed=sum(p.numel() for p in models[arm][0].parameters()))
    paired = {a + "_minus_" + b: stats(times[a] - times[b])
              for a, b in (("B8_memory", "B8_static"), ("B8_history", "B8_memory"), ("C8_memory", "B8_memory"))}
    info = dict(source=sha(Path(__file__)), refs=refs, cpu=cpu_name(), threads=1, batch=1, torch=torch.__version__,
                numpy=np.__version__, seeds=mw.SEEDS, order_seed=SEED, warmups_per_arm=WARM,
                windows=len(checked), repetitions=REPEATS, hard_stages=[24, 24], cache_max_abs_error=0.,
                scope=["Independent CPU float32 readouts with float64 averaging of three seed probabilities.",
                       "Compare replayed features to the sealed cache and predictions to a batched CPU reference.",
                       "Median and P95 over 144 trials per arm, paired by window and repetition.",
                       "Precomputed camera features, detections, CF initial, LQR, paths and road summaries in RAM.",
                       "Includes packing, sm.update, sm.query, normalization, design, readouts and probability mean.",
                       "No upstream perception, I/O, action selection, controller or score. Not additive to GPU timings."],
                arms=summary, paired_ms=paired, trials=records)
    with DEST.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(cpu=info["cpu"], arms=summary, paired_ms=paired), indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
