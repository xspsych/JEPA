"""Cost of the two pairs of fields used by adaptive margins; no downstream policy."""
import json
from pathlib import Path
from time import perf_counter

import roadmargin_bench as bench
from roadmargin_bench import CHANNELS, DINO, OUT, WARMUP, eight, geo, np, read, sha, stats, torch


DEST = bench.DEST.with_name("bench_combined.json")
STAGES = ("upload", "dino_pca", "height_planes", "lift_join", "gaussian", "cnn_pair",
          "a8_lift_join", "a8_cnn_pair")


@torch.inference_mode()
def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    single = read(bench.DEST)
    assert sha(Path(bench.__file__)) == single["source"] and sha(OUT / "eval.json") == single["evaluation"]
    assert all(sha(OUT / "trained" / (k + ".json")) == h for k, h in single["trained"].items())
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    rows = read(OUT / "roster.json")["rows"]
    tokens = {r["token"]: i for i, r in enumerate(rows) if r["split"] == "test"}
    select = [tokens[s["token"]] for s in single["trials"]["A8"]]
    warm = [i for i, r in enumerate(rows) if r["split"] == "cal"][:WARMUP]
    images, projections = bench.windows(rows, np.r_[warm, select])
    heads, saved = bench.heads_and_reference(rows, select)
    assert sha(DINO / "context.json") == read(OUT / "inputs.json")["dino"]
    assert sha(DINO / "context.npz") == read(DINO / "context.json")["meta"]
    with np.load(DINO / "context.npz") as data:
        mean, basis, std = (torch.tensor(data[k], device="cuda") for k in ("mean", "basis", "std"))
    dino, (mu, sigma) = bench.network()
    xy = geo.mesh("cuda")
    coords = (xy / torch.tensor([60., 32.], device="cuda")).permute(2, 0, 1)[None].half()
    zero = xy.new_zeros(1, 1, *geo.SIZE)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES) + 1)]

    def predict(k, field):
        u = torch.cat([field.half(), coords], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return sum(torch.stack(head(u), 1) for head in heads[k]) / len(heads[k])

    def infer(arm, frames, matrices):
        events[0].record()
        rgb = frames.cuda().permute(0, 3, 1, 2).float() / 255.
        proj = matrices.cuda()[None]
        events[1].record()
        x = torch.nn.functional.interpolate(rgb, size=(224, 448), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = dino.forward_features((x - mu) / sigma)[:, 5:]
        p = (f.float() - mean) @ basis[:, :CHANNELS] / std[:CHANNELS]
        patches = p.clamp(-7, 7).transpose(1, 2).reshape(1, 32, CHANNELS, 16, 32).half().contiguous().float()
        del x, f, p
        rgb = rgb.contiguous()[None]
        events[2].record()

        def lift(z, trust, spread):
            return eight.join(*(geo.lift(rgb[:, s], patches[:, s], proj[:, s], xy, z, trust, spread)
                                for s in (slice(None, 16), slice(16, None))))

        z, trust, spread = bench.height(rgb, proj, xy)
        events[3].record()
        field = lift(z, trust, spread)
        events[4].record()
        if arm == "C8":
            field = geo.splat(field, xy, z, geo.scales(xy, trust, spread))
        events[5].record()
        output = predict(arm, field)
        events[6].record()
        flat = lift(zero, zero, zero)
        events[7].record()
        reference = predict("A8", flat)
        events[8].record()
        return reference, output

    records = {"A8+B8": [], "A8+C8": []}
    predictions = {k: {arm: np.empty_like(saved[arm]) for arm in k.split("+")} for k in records}
    for i in range(len(images)):
        frames, matrices = images[i], projections[i]
        for j, arm in enumerate(("B8", "C8") if i % 2 == 0 else ("C8", "B8")):
            pair = "A8+" + arm
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            outputs = infer(arm, frames, matrices)
            torch.cuda.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            peak = torch.cuda.max_memory_allocated()
            if i >= WARMUP:
                index = i - WARMUP
                stage = {k: events[n].elapsed_time(events[n + 1]) for n, k in enumerate(STAGES)}
                if arm == "B8":
                    stage["gaussian"] = 0.
                records[pair].append(dict(token=rows[select[index]]["token"], order=j, wall_ms=elapsed,
                                          stage_ms=stage, peak_mib=peak / bench.MIB,
                                          delta_mib=(peak - baseline) / bench.MIB))
                predictions[pair]["A8"][index] = outputs[0][0].cpu().numpy()
                predictions[pair][arm][index] = outputs[1][0].cpu().numpy()
            del outputs
    summary = {}
    for pair, trials in records.items():
        arm = pair.split("+")[1]
        result = bench.summarize(trials, predictions[pair][arm], saved[arm], arm)
        flat = bench.summarize(trials, predictions[pair]["A8"], saved["A8"], "A8")
        result["prediction_errors"] = {"A8": flat["prediction_errors"], arm: result["prediction_errors"]}
        work = result["operations_per_window"]
        work["field_passes"] *= 2
        work["lift_grid_samples_per_channel"] *= 2
        result["stage_ms"] = {s: stats([t["stage_ms"][s] for t in trials]) for s in STAGES}
        result["a8_extra_ms"] = stats([t["stage_ms"]["a8_lift_join"] + t["stage_ms"]["a8_cnn_pair"]
                                       for t in trials])
        summary[pair] = result
    delta = stats([c["wall_ms"] - b["wall_ms"] for b, c in zip(*records.values(), strict=True)])
    info = dict(source=sha(Path(__file__)), single_bench=sha(bench.DEST),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                batch=1, head_seeds=bench.train.SEEDS, warmups_per_arm=WARMUP,
                scope=single["scope"] + " One DINO pass per pair. Both fields output separately on GPU. "
                      "No sampling of trajectory corners or margin computation.",
                arms=summary, paired_wall_ms={"A8+C8_minus_A8+B8": delta}, trials=records)
    with DEST.open("x", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(json.dumps(dict(arms=summary, paired_wall_ms=info["paired_wall_ms"]), indent=2))


if __name__ == "__main__":
    main()
