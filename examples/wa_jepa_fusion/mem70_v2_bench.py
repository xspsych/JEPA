"""Paired CPU replay of the two frozen memory implementations. No labels or scoring."""
from itertools import permutations
import json
import os
from pathlib import Path
from time import perf_counter_ns

import mem70_bench as old
from mem70_bench import MARGIN, WARM, REPEATS, SEED, gather, mw, np, read, sha, sm, stats, torch, threadpool_limits
from qinmeng_worldmodel import track_assignment as ta
import joblib
import sklearn


V1 = old.OUT
OUT = V1.parent / "mem70-v2"
DEST = OUT / "bench.json"
ARMS = ("B8_memory", "C8_memory")
STAGES = ("prepare", "pair_table", "association", "velocity", "scan", "static_ema", "query",
          "normalize_design", "readout", "probability_mean")


def models(folder):
    locked = read(folder / "locked.json")
    for f in ("cache.npz", "cache.json", "norm.npz"):
        assert sha(folder / f) == locked["refs"][f]
    assert list(mw.SEEDS) == locked["seeds"]
    with np.load(folder / "norm.npz", allow_pickle=False) as z:
        params = dict(z)
    width = sum(len(params[k + "_mean"]) for k in mw.FIELDS[:4])
    nets = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for seed, spec in zip(mw.SEEDS, locked["records"][arm], strict=True):
            path = folder / "models" / f"{arm}_{seed}.pt"
            assert spec["path"] == path.name and spec["sha"] == sha(path)
            net = mw.Readout(width)
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            nets[arm].append(net.eval().requires_grad_(False))
    return params, nets


def replay(packet, arm, params, nets, zeros, appearance, forests):
    camera, ego, initial, first, det, times, corners, paths, road = packet
    color, edge = appearance
    link, motion = forests
    t0 = perf_counter_ns()
    scene = np.concatenate((ego, camera.reshape(4, -1)), axis=1)
    data = dict(zeros, prior=initial.reshape(1, 128), current=scene[-1:],
                action=np.concatenate((paths, first.reshape(1, 25, 24)), axis=2))
    data[arm[:2]] = road
    t1 = perf_counter_ns()
    idx, features = ta.pair_table(det[None], times[None], color, edge, ego[None])
    profile = np.zeros((1, 4, 16, 4, 16, 3), np.float32)
    scores = np.empty((len(idx), 3), np.float32)
    t2 = perf_counter_ns()
    if len(idx):
        scores[:, 0] = link.predict_proba(features)[:, 1]
    t3 = perf_counter_ns()
    if len(idx):
        scores[:, 1:] = motion.predict(features)
    t4 = perf_counter_ns()
    profile[tuple(idx.T)] = scores
    tracks, chains = ta.scan(det, times, profile[0], ego[:, 4:6])
    t5 = perf_counter_ns()
    snapshot = sm.update(None, det[-1], times[-1], scene[-1], scene[-1, 4:6])
    # Run only the V1 scene filter; V2 scan already performed the association work.
    ema = scene[0].astype(float)
    for j in range(1, 4):
        dt = float(times[j]) - float(times[j-1])
        decay = np.exp(-dt/.8) if dt <= sm.MAX_MISS_S else 0.
        ema = decay * ema + (1. - decay) * scene[j].astype(float)
    data["ema"] = (ema - scene[-1])[None].astype(np.float32)
    t6 = perf_counter_ns()
    data["static"] = sm.query(snapshot.tracks[None], corners)
    data["dynamic"] = sm.query(tracks[None], corners)
    t7 = perf_counter_ns()
    tensors = tuple(torch.from_numpy(a) for a in mw.design(mw.normalize(data, params), arm, np.array([0])))
    t8 = perf_counter_ns()
    logits = [m(*tensors) for m in nets]
    t9 = perf_counter_ns()
    prob = np.stack([mw.predict(a).numpy() for a in logits]).astype(float).mean(0)
    t10 = perf_counter_ns()
    elapsed = np.diff([t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10])*1.e-6
    timing = dict(total_ms=(t10 - t0)*1.e-6, stage_ms=dict(zip(STAGES, elapsed.tolist())),
                  pairs=len(idx), forests_ms=(t4 - t2)*1.e-6)
    return prob, timing, data, tracks, chains


def summarize(rec):
    result = {}
    for arm, rows in rec.items():
        result[arm] = dict(total_ms=stats([r["total_ms"] for r in rows]),
                           stage_ms={k: stats([r["stage_ms"][k] for r in rows]) for k in rows[0]["stage_ms"]})
        if "forests_ms" in rows[0]:
            result[arm]["forests_ms"] = stats([r["forests_ms"] for r in rows])
    return result


@torch.inference_mode()
def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    baseline = read(V1 / "bench.json")
    assert baseline["source"] == sha(Path(old.__file__)) and baseline["cpu"] == old.cpu_name()
    tokens, stage = old.select_tokens()
    for arm in ARMS:
        assert [r["token"] for r in baseline["trials"][arm]] == tokens[WARM:] * REPEATS
    cache = read(OUT / "cache.json")
    assoc = OUT / "association.joblib"
    def rel(p):
        return Path(os.path.relpath(p, OUT)).as_posix()
    for file in (assoc, Path(ta.__file__), Path(sm.__file__), V1 / "association/appearance.json"):
        assert cache["refs"][rel(file)] == sha(file)
    forests = joblib.load(assoc)
    for forest in forests:
        forest.n_jobs = 1
    files = [assoc, Path(old.__file__), Path(mw.__file__), Path(sm.__file__), Path(ta.__file__),
             Path(__file__).with_name("mem70_v2_cache.py"), V1 / "bench.json",
             V1 / "objects.npz", V1 / "panel.npz", V1 / "association/appearance.npz", MARGIN / "eval_poses.npz",
             *[f / k for f in (V1, OUT) for k in ("locked.json", "norm.npz", "cache.npz", "cache.json")]]
    refs = {rel(f): sha(f) for f in files}
    cached = gather(OUT / "cache.npz", (*mw.FIELDS, "tracks", "chains"), tokens)
    norms, nets = models(OUT)
    old_norms, old_nets = models(V1)
    zeros = {k: np.zeros_like(cached[k][:1]) for k in mw.FIELDS}
    panel = gather(V1 / "panel.npz", ("camera", "ego", "initial", "first"), tokens)
    obs = gather(V1 / "objects.npz", ("objects", "time"), tokens)
    appearance = gather(V1 / "association/appearance.npz", ("color", "edge"), tokens)
    corners = gather(MARGIN / "eval_poses.npz", ("xy",), tokens)["xy"][:, :, 10::10]
    normalized = mw.normalize(cached, norms)
    expected, errors = {}, {a: 0. for a in ARMS}
    for arm in ARMS:
        x = tuple(torch.from_numpy(a) for a in mw.design(normalized, arm, np.arange(len(tokens))))
        expected[arm] = np.stack([mw.predict(net(*x)).numpy() for net in nets[arm]]).astype(float).mean(0)
    records = [{arm: [] for arm in ARMS} for _ in range(2)]
    rng = np.random.default_rng(SEED)
    orders = list(permutations((0, 1, 2, 3)))
    for rep in range(REPEATS):
        schedule = [orders[k] for _ in range(2) for k in rng.permutation(len(orders))]
        if not rep:
            schedule = orders[:WARM] + schedule
        for i, order in enumerate(schedule, WARM if rep else 0):
            sl = slice(i, i+1)
            inputs = (panel["camera"][i], panel["ego"][i], panel["initial"][i], panel["first"][i],
                      obs["objects"][i], obs["time"][i], corners[sl], cached["action"][sl, :, :24])
            style = appearance["color"][sl], appearance["edge"][sl]
            for pos, code in enumerate(order):
                ver, name = divmod(code, 2)
                arm = ARMS[name]
                packet = (*inputs, cached[arm[:2]][sl])
                if ver:
                    pred, timing, fields, tracks, chains = replay(packet, arm, norms, nets[arm], zeros, style, forests)
                    errors[arm] = max(errors[arm], float(np.abs(pred[0] - expected[arm][i]).max()))
                    np.testing.assert_allclose(pred[0], expected[arm][i], atol=1.e-5, rtol=0.)
                    if rep == 0 and not name:
                        np.testing.assert_array_equal(tracks.astype(np.float32), cached["tracks"][i])
                        np.testing.assert_array_equal(chains, cached["chains"][i])
                        for key in ("prior", "current", "action", "ema", "static", "dynamic"):
                            np.testing.assert_array_equal(fields[key], cached[key][sl], strict=True)
                else:
                    _, timing, _, _ = old.replay(packet, arm, old_norms, old_nets[arm], zeros)
                if i >= WARM:
                    records[ver][arm].append(dict(token=tokens[i], stage=stage[tokens[i]],
                                                  repeat=rep, position=pos, **timing))
    previous, current = records
    paired = {}
    for arm in ARMS:
        for rec in records:
            assert [r["token"] for r in rec[arm]] == tokens[WARM:] * REPEATS
        paired[arm] = stats([b["total_ms"] - a["total_ms"] for a, b in
                             zip(previous[arm], current[arm], strict=True)])
    pairs = [r["pairs"] for r in current[ARMS[0]][:48]]
    info = dict(source=sha(Path(__file__)), refs=refs, cpu=old.cpu_name(), threads=1,
                jobs_per_forest=1, trees=[m.n_estimators for m in forests], sklearn=sklearn.__version__,
                batch=1, seeds=mw.SEEDS, windows=48, warmups_per_arm=WARM, repetitions=REPEATS,
                torch=torch.__version__, numpy=np.__version__, order_seed=SEED, hard_stages=[24, 24],
                pairs_per_window=dict(**stats(pairs), minimum=min(pairs), maximum=max(pairs), total=sum(pairs)),
                max_abs_probability_error=errors, cache_max_abs_error=0., chain_mismatches=0,
                scope=["Interleaved V1 and V2 CPU float32 inference. Use the same 48 Hard windows three times.",
                       "V2 times pair generation, both forests, scan, current snapshot and V1 EMA, both queries, "
                       "normalization, three readouts and float64 probability averaging.",
                       "Camera features, boxes, appearance histograms, CF initial, LQR, paths and roads are in RAM. "
                       "No upstream processing, I/O, selection, control, or scoring. No labels used.",
                       "V2 checks all tracks, chains and dynamic features against cache and probabilities against "
                       "batched CPU inference. Deltas use V1 rerun in the same process and order-balanced trials."],
                arms=summarize(current), v1_rerun=summarize(previous), paired_v2_minus_v1_ms=paired,
                v1_original={k: baseline["arms"][k]["total_ms"] for k in ARMS},
                trials=current, v1_trials=previous)
    with DEST.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in info.items() if k not in ("trials", "v1_trials", "refs")}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
