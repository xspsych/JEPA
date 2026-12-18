"""Extend the historical and latent probes to the frozen evaluation roster. CPU only."""
import inspect
import json
import os
from pathlib import Path, PurePosixPath

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import suff70_history as hist
import suff70_inputs as inputs
from suff70_history import LAB, ROOT, VIEWS, EGO, history, read, sha
from suff70_inputs import CF, SEEDS, ft, torch, np, threadpool_limits
from query70_issue import panels
import horizon70_context as hc


OUT = LAB / "mem70-v1"
MARGIN = LAB / "roadmargin-v1"
ORDER = LAB / "roadfix-v1/inputs.npz"
SHAPE = dict(initial=(2, 64), first=(25, 4, 6), end=(25, 2, 48), camera=(4, 8, 24), ego=(4, 7))


def refs_for(files):
    return {Path(os.path.relpath(f, OUT)).as_posix(): sha(f) for f in files}


def get_order():
    assert sha(ORDER) == read(ORDER.with_suffix(".json"))["data"]
    with np.load(ORDER, allow_pickle=False) as z:
        tokens = z["token"]
    assert tokens.shape == (2151,) and len(set(tokens)) == len(tokens)
    np.testing.assert_array_equal(tokens[:1149], [r["token"] for r in read(inputs.ROSTER)["rows"]])
    return tokens[1149:]


def camera_history(tokens):
    meta = read(MARGIN / "panel.json")
    feat = read(MARGIN / "panel_features.json")
    path = Path(feat["features"])
    assert meta["source"] == sha(Path(__file__).with_name("roadmargin_panel.py"))
    assert feat["source"] == sha(Path(__file__).with_name("roadmargin_infer.py"))
    assert feat["inputs"] == sha(MARGIN / "panel.json")
    assert meta["data"] == sha(MARGIN / "panel.npz")
    assert tuple(meta["views"] + meta["extra_views"]) == VIEWS
    assert meta["windows"] == len(tokens) and (meta["hard"], meta["regular"]) == (844, 158)
    assert feat["count"] == meta["images"] and feat["channels"] == 24
    assert feat["digest"] == sha(path)
    pca = read(hist.PCA.with_suffix(".json"))
    assert feat["pca"] == pca["meta"] == sha(hist.PCA) and pca["checkpoint"] == feat["base"]
    bank = np.load(path, mmap_mode="r", allow_pickle=False)
    assert bank.shape == (feat["count"], 24, 16, 32) and bank.dtype == np.float16
    with np.load(MARGIN / "panel.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"], tokens)
        ids = np.concatenate([z[k].reshape(len(tokens), 4, 4) for k in ("indices", "extra_indices")], 2)
        np.testing.assert_array_equal(np.unique(ids), np.arange(len(bank)))
        data = {k: z[k] for k in ("history", "times", "poses", "paths")}
        data["ids"] = ids
    np.testing.assert_array_equal(data["history"][:, -1], tokens)
    assert (np.diff(data["times"], axis=1) > 0.).all() and (data["times"][:, -1] == 0.).all()
    pooled = np.empty((len(bank), 24), np.float32)
    for j in range(0, len(bank), 128):
        sl = slice(j, j + 128)
        pooled[sl] = bank[sl].mean(axis=(-2, -1), dtype=np.float32)
    result = pooled[ids]
    check = bank[ids[::31]].astype(np.float64).mean(axis=(-2, -1))
    np.testing.assert_allclose(result[::31], check, atol=2.e-6, rtol=0.)
    return result, data, dict(path=str(path), sha256=feat["digest"], frames=len(bank))


def ego_history(tokens, rows, camera):
    # Recover the identical cutoff bindings used when panel.npz was produced.
    lookup = inspect.getclosurevars(hc.bind([], rows)).nonlocals["info"]
    assert list(lookup) == list(tokens)
    ego = np.empty((len(tokens), 4, 7), np.float32)
    sources = {}
    synthetic_count = 0
    max_error = 0.
    for n, (token, (path, i)) in enumerate(lookup.items()):
        if path not in sources:
            sources[path] = sha(path)
        if i is None:
            with path.open("rb") as f:
                raw = hc.SceneReader(f).load()
            assert raw["scene_metadata"]["num_history_frames"] == 4
            assert raw["scene_metadata"]["initial_token"] == token
            frames = raw["frames"][:4]
            world, dynamics, _ = history.synthetic_arrays(frames)
            synthetic_count += 1
            del raw
        else:
            assert i >= 3
            frames = hc.seq(path)[i-3:i+1]
            world, dynamics, _ = history.original_arrays(frames, 3)
        assert len(frames) == 4 and [f["token"] for f in frames] == camera["history"][n].tolist()
        stamps = np.asarray([int(f["timestamp"]) for f in frames], np.int64)
        np.testing.assert_array_equal((stamps - stamps[-1]) * 1.e-6, camera["times"][n])
        local = history.local_poses(world)
        max_error = max(max_error, float(np.abs(local - camera["poses"][n]).max()))
        assert max_error < 1.e-9, (token, max_error)
        ego[n] = np.column_stack([dynamics, local])
        for tick, frame in enumerate(frames):
            for j, name in enumerate(VIEWS):
                view = frame["camera_dict"][name.lower()] if i is None else frame["cams"][name]
                path_id = camera["ids"][n, tick, j]
                assert str(PurePosixPath(view["data_path"])) == camera["paths"][path_id]
    assert (ego[:, -1, 4:] == 0).all()
    return ego, dict(max_pose_error=max_error, synthetic_windows=synthetic_count,
                     raw_sources={hist.reference(p): h for p, h in sources.items()})


def latent_history(tokens):
    signatures = read(CF / "signatures.json")
    assert sha(CF / "locked.json") == signatures["locked.json"]
    lock = read(CF / "locked.json")
    nets = ft.load_models({f"cf_{s}": lock["models"][f"cf_{s}"] for s in SEEDS})
    res = ft.resources()
    blocks, rows, checks = [], {}, {}
    for added, span in ((False, slice(0, 708)), (True, slice(708, 1002))):
        tag = "panel/" if added else ""
        folder = CF / tag
        assert sha(folder / "issued.json") == signatures[tag + "issued.json"]
        issued = read(folder / "issued.json")
        assert sha(folder / "predicted.npz") == issued["refs"]["predicted.npz"]
        d = panels(added)[0]
        np.testing.assert_array_equal(d["token"], tokens[span])
        np.testing.assert_array_equal(list(issued["rows"]), tokens[span])
        # Pass only the observation fields and planned paths, never the issued decisions.
        obs, _ = ft.observed({k: d[k] for k in ("token", "paths", "history", "camera")}, res, added)
        states, pred = inputs.trace(nets, obs)
        errors = inputs.reproduce(tag + "predicted", tokens[span], pred)
        with np.load(folder / "predicted.npz", allow_pickle=False) as z:
            now, terminal, _ = pred["cf"]
            joint = ft.fw.backup(now[..., 0].astype(float), terminal[..., 0].astype(float), "cf")
            policy = ft.fw.propose(d["paths"], joint, z["risk"]).select(lock["cuts"]["cf"])
        def choice(name):
            return np.array([r["choices"][name]["action"] for r in issued["rows"].values()])
        keep = choice("history")
        np.testing.assert_array_equal(np.where(keep, keep, policy), choice("cf"))
        blocks.append(dict(initial=states["initial"], first=obs["first"].numpy(), end=states["end"]))
        rows.update({t: dict(panel=r["panel"], stage=r["stage"]) for t, r in issued["rows"].items()})
        checks["panel" if added else "main"] = dict(windows=len(policy), max_abs_error=errors,
                                                     cf_action_mismatches=0)
        print("verified", tag or "main", len(policy), max(errors.values()), flush=True)
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}, rows, checks


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    tokens = get_order()
    files = [ORDER, ORDER.with_suffix(".json"), Path(inputs.__file__), Path(hist.__file__),
             Path(ft.__file__), Path(ft.fw.__file__), Path(hc.__file__), Path(history.__file__),
             Path(__file__).with_name("query70_issue.py"), inputs.ROSTER,
             *[inputs.OUT / k for k in ("inputs.json", "history.json")],
             *[CF / k for k in ("locked.json", "signatures.json", "cf_721.pt", "cf_722.pt",
                                "issued.json", "panel/issued.json", "predicted.npz", "panel/predicted.npz")],
             *[MARGIN / k for k in ("panel.npz", "panel.json", "panel_features.json")],
             *[LAB / k for k in ("social70-v2/panel/inputs.npz", "social70-v2/panel/control.npz",
                                  "social70-v2/control.npz", "social70-v2/panel/tail.npz", "social70-v2/tail.npz",
                                  "value70-v3/history.npz", "recover70-v2/observations.npz", "recover70-v2/extra.npz",
                                  "peer70-v1/history_grid.npz", "advantage70-v1/norm.npz", "encoder70-v1/pooled.npz")]]
    for name, module in (("inputs", inputs), ("history", hist)):
        assert read(inputs.OUT / (name + ".json"))["source"] == sha(Path(module.__file__))
    for name, h in read(inputs.OUT / "inputs.json")["refs"].items():
        if name.endswith(".py"):
            assert sha(inputs.OUT / name) == h
    refs = refs_for(files)
    latent, rows, forecast = latent_history(tokens)
    camera, observations, bank = camera_history(tokens)
    print("pooled camera frames", bank["frames"], flush=True)
    ego, audit = ego_history(tokens, rows, observations)
    arrays = dict(token=tokens, **latent, camera=camera, ego=ego)
    for k, shape in SHAPE.items():
        a = arrays[k]
        assert a.shape == (1002, *shape) and a.dtype == np.float32 and np.isfinite(a).all(), k
    OUT.mkdir(exist_ok=True)
    dest = OUT / "panel.npz"
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(dest, allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, a in arrays.items():
            np.testing.assert_array_equal(z[k], a, strict=True)
    report = dict(data=sha(dest), source=sha(Path(__file__)), refs=refs, windows=len(tokens),
                  shapes={k: list(a.shape) for k, a in arrays.items()}, seeds=SEEDS, views=VIEWS, ego_fields=EGO,
                  order="roadfix-v1/inputs.npz token[1149:]. 708 main and 294 panel. Oldest through current.",
                  forecast=forecast, features=bank, audit=audit, raw_sources_base=str(ROOT),
                  limits=["Evaluation roster only. Predicted CF metrics and actions checked after feature extraction.",
                          "Initial includes the frozen reference plan. End also includes candidate-specific features.",
                          "First uses LQR responses to complete four-second plans with preview of later planned knots.",
                          "Camera is per-view spatial mean of the same frozen DINO PCA bank, without depth labels.",
                          "Ego uses only the four observations through the cutoff. No actual future or scoring targets."])
    meta = dest.with_suffix(".json")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if meta.exists():
        assert read(meta) == json.loads(text)
    else:
        with meta.open("x", encoding="utf-8") as f:
            f.write(text)
    print(report["shapes"], audit["max_pose_error"], report["data"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
