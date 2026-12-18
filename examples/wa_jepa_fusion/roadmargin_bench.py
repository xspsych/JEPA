"""Single-window no-LiDAR latency from CPU RGB + projections to two GPU road fields."""
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import gsroad_eight as eight
from gsroad_eight import CHANNELS, DINO, OUT, WEIGHT_SHA, digest, geo, network, np, read, sha, torch
import gsroad_train as train


DEST = OUT.parent / "roadmargin-v1" / "bench.json"
ARMS = ("A8", "B8", "C8")
STAGES = ("upload", "dino_pca", "height_planes", "lift_join", "gaussian", "cnn_pair")
SEED = 12345
WARMUP = 6
PER_DRIVE = 16
MIB = 2**20


def windows(rows, select):
    """Gather both four-camera streams in RAM, with time-major order within a stream."""
    rgb, projections = [], []
    for key in ("inputs", "extra"):
        meta = read(OUT / (key + ".json"))
        assert digest(meta["rgb"]) == meta["rgb_sha"]
        assert sha(OUT / (key + ".npz")) == meta["data"]
        with np.load(OUT / (key + ".npz")) as data:
            np.testing.assert_array_equal(data["token"], [r["token"] for r in rows])
            ids = data["indices"][select]
            projections.append(data["projection"][select])
        rgb.append(np.load(meta["rgb"], mmap_mode="r")[ids])
    images = torch.from_numpy(np.concatenate(rgb, axis=1))
    proj = torch.from_numpy(np.concatenate(projections, axis=1).astype(np.float32))
    assert images.shape == (len(select), 32, 192, 352, 3) and images.dtype == torch.uint8
    assert proj.shape == (len(select), 32, 3, 4) and torch.isfinite(proj).all()
    return images, proj


def heads_and_reference(rows, select):
    heads, saved = {}, {}
    cfg = read(OUT / "projected8.json")
    assert cfg["module"] == sha(Path(geo.__file__)) and cfg["source"] == sha(Path(eight.__file__))
    assert cfg["inputs"] == sha(OUT / "extra.json") and cfg["features"] == sha(OUT / "features8.json")
    assert read(OUT / "extra.json")["inputs"] == sha(OUT / "inputs.json")
    for arm in ARMS:
        meta = read(OUT / "trained" / (arm + ".json"))
        assert meta["refs"]["projected"] == sha(OUT / "projected8.json")
        assert meta["refs"]["code"] == sha(Path(train.__file__))
        assert meta["refs"]["roster"] == sha(OUT / "roster.json")
        assert meta["seeds"] == list(train.SEEDS)
        heads[arm] = []
        for seed in train.SEEDS:
            # Fold 3 is trained on all fit data, then applied to calibration and test.
            path = OUT / "trained" / f"{arm}_3_{seed}.pt"
            assert sha(path) == meta["weights"][path.name]
            model = train.Field()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            heads[arm].append(model.eval().cuda().to(memory_format=torch.channels_last))
        path = OUT / "trained" / (arm + ".npz")
        assert digest(path) == meta["data"]
        with np.load(path) as data:
            np.testing.assert_array_equal(data["token"], [r["token"] for r in rows])
            saved[arm] = np.stack([data[k][select] for k in ("sdf", "logit")], 1)
    return heads, saved


def height(rgb, proj, xy):
    z1, t1, s1 = geo.planes(rgb[:, :16], proj[:, :16], xy)
    z2, t2, s2 = geo.planes(rgb[:, 16:], proj[:, 16:], xy)
    denom = (t1 + t2).clamp_min(.0001)
    z = (z1 * t1 + z2 * t2) / denom
    spread = torch.where(t1 + t2 > 0, (s1 * t1 + s2 * t2) / denom, s1)
    return z, torch.maximum(t1, t2), spread


def stats(values):
    return dict(zip(("median", "p95"), np.percentile(values, [50, 95]).tolist()))


def summarize(records, pred, ref, arm):
    diff = abs(pred - ref)
    assert np.isfinite(diff).all()
    errors = {k: dict(mae=float(d.mean(dtype=np.float64)), maximum=float(d.max()))
              for k, d in zip(("sdf_m", "logit"), diff.transpose(1, 0, 2, 3), strict=True)}
    cells = int(np.prod(geo.SIZE))
    work = dict(input_frames=32, dino_patches=32 * 16 * 32, field_cells=cells,
                height_grid_samples=0 if arm == "A8" else cells * 32 * len(geo.LEVELS),
                lift_grid_samples_per_channel=cells * 32,
                gaussian_neighbor_slots=cells * 25 if arm == "C8" else 0,
                gaussian_weighted_channels=27 if arm == "C8" else 0, field_passes=len(train.SEEDS))
    return dict(windows=len(records), wall_ms=stats([r["wall_ms"] for r in records]),
                stage_ms={k: stats([r["stage_ms"][k] for r in records]) for k in STAGES},
                peak_allocated_mib=max(r["peak_mib"] for r in records),
                peak_above_resident_mib=max(r["delta_mib"] for r in records),
                prediction_errors=errors, operations_per_window=work)


@torch.inference_mode()
def main():
    if not (OUT / "eval.json").is_file():
        raise RuntimeError("Wait for gsroad-v1 evaluation to finish before benchmarking.")
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(SEED)
    rows = read(OUT / "roster.json")["rows"]
    drives = sorted({r["drive"] for r in rows if r["split"] == "test"})
    test = [[i for i, r in enumerate(rows) if r["split"] == "test" and r["drive"] == d] for d in drives]
    select = rng.permutation(np.concatenate([rng.choice(t, PER_DRIVE, replace=False) for t in test]))
    warm = [i for i, r in enumerate(rows) if r["split"] == "cal"][:WARMUP]
    orders = list(permutations(ARMS))
    assert len(select) % len(orders) == 0 and len(warm) == len(orders)
    schedule = orders + [orders[j] for _ in range(len(select) // len(orders))
                         for j in rng.permutation(len(orders))]
    images, projections = windows(rows, np.r_[warm, select])
    heads, saved = heads_and_reference(rows, select)
    meta = read(DINO / "context.json")
    assert sha(DINO / "context.json") == read(OUT / "inputs.json")["dino"]
    assert meta["checkpoint"] == WEIGHT_SHA and meta["meta"] == sha(DINO / "context.npz")
    with np.load(DINO / "context.npz") as data:
        mean, basis, std = (torch.tensor(data[k], device="cuda") for k in ("mean", "basis", "std"))
    dino, (mu, sigma) = network()
    xy = geo.mesh("cuda")
    coords = (xy / torch.tensor([60., 32.], device="cuda")).permute(2, 0, 1)[None].half()
    zero = xy.new_zeros(1, 1, *geo.SIZE)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES) + 1)]

    def infer(arm, frames, matrices):
        events[0].record()
        rgb = frames.cuda().permute(0, 3, 1, 2).float() / 255.
        proj = matrices.cuda()[None]
        events[1].record()
        x = torch.nn.functional.interpolate(rgb, size=(224, 448), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = dino.forward_features((x - mu) / sigma)[:, 5:]
        p = (f.float() - mean) @ basis[:, :CHANNELS] / std[:CHANNELS]
        # Retain both fp16 cache rounding steps, without transferring caches through disk.
        patches = p.clamp(-7, 7).transpose(1, 2).reshape(1, 32, CHANNELS, 16, 32).half().contiguous().float()
        del x, f, p
        rgb = rgb.contiguous()[None]
        events[2].record()
        z, trust, spread = (zero, zero, zero) if arm == "A8" else height(rgb, proj, xy)
        events[3].record()
        field = eight.join(*(geo.lift(rgb[:, s], patches[:, s], proj[:, s], xy, z, trust, spread)
                             for s in (slice(None, 16), slice(16, None))))
        events[4].record()
        if arm == "C8":
            field = geo.splat(field, xy, z, geo.scales(xy, trust, spread))
        events[5].record()
        u = torch.cat([field.half(), coords], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = sum(torch.stack(head(u), 1) for head in heads[arm]) / len(heads[arm])
        events[6].record()
        return output

    records = {arm: [] for arm in ARMS}
    predictions = {arm: np.empty_like(saved[arm]) for arm in ARMS}
    for i, order in enumerate(schedule):
        frames, matrices = images[i], projections[i]
        for arm in order:
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            output = infer(arm, frames, matrices)
            torch.cuda.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            peak = torch.cuda.max_memory_allocated()
            if i >= WARMUP:
                index = i - WARMUP
                stage = {k: events[j].elapsed_time(events[j + 1]) for j, k in enumerate(STAGES)}
                if arm == "A8":
                    stage["height_planes"] = 0.
                if arm != "C8":
                    stage["gaussian"] = 0.
                records[arm].append(dict(token=rows[select[index]]["token"], order=order.index(arm),
                                         wall_ms=elapsed, stage_ms=stage, peak_mib=peak / MIB,
                                         delta_mib=(peak - baseline) / MIB))
                predictions[arm][index] = output[0].cpu().numpy()
            del output
        if (i + 1) % 12 == 0:
            print("windows including warm-up", i + 1, flush=True)
    summary = {k: summarize(records[k], predictions[k], saved[k], k) for k in ARMS}
    times = {k: np.array([r["wall_ms"] for r in records[k]]) for k in ARMS}
    paired = {k + "_minus_" + ref: stats(times[k] - times[ref])
              for k, ref in [("B8", "A8"), ("C8", "B8"), ("C8", "A8")]}
    result = dict(source=sha(Path(__file__)), evaluation=sha(OUT / "eval.json"),
                  trained={k: sha(OUT / "trained" / (k + ".json")) for k in ARMS},
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  batch=1, seed=SEED, head_seeds=train.SEEDS, warmups_per_arm=WARMUP,
                  test_windows_per_drive={d: PER_DRIVE for d in drives}, grid=geo.SIZE,
                  scope="RAM 32 RGB uint8 192x352 + projections to synchronized GPU SDF and logit. "
                        "No JPEG decode, disk I/O, calibration, planning, controller, or output download. "
                        "No feature or history reuse. All 6 CNNs resident in each peak. "
                        "Wall clock includes H2D. Stages use CUDA event intervals, including dispatch gaps. "
                        "DINO and CNN autocast bf16. Operation counts are dense grid slots, not FLOPs.",
                  arms=summary, paired_wall_ms=paired, trials=records)
    DEST.parent.mkdir(exist_ok=True)
    with DEST.open("x", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(json.dumps(dict(arms=summary, paired_wall_ms=paired), indent=2))


if __name__ == "__main__":
    main()
