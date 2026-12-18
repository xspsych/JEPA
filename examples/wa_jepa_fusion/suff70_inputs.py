"""Export the frozen CF trajectories from observations only, without fitting a probe."""
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import failure70_train as ft
from failure70_train import np, torch, read, sha, threadpool_limits
from value70_train import log_frames, original


CF = ft.OUT
LAB = CF.parent
OUT = LAB / "suff70-v1"
ROSTER = LAB / "gsroad-v1/roster.json"
SEEDS = (721, 722)
SIZES = {"context": (215,), "first": (25, 4, 6), "x": (25, 565), "action": (6, 4, 6),
         "initial": (2, 64), "hidden": (25, 2, 4, 64), "end": (25, 2, 48)}


def holdout_observations(rows):
    """Use the observation subset of old.load_train. Its full loader also reads labels."""
    samples = {r["token"]: r for r in read(ft.V3 / "roster.json")["samples"]}
    checksums = read(ft.V3 / "labels.json")["files"]
    paths, cameras, history = [], [], []
    for row in rows:
        token = row["token"]
        r = samples[token]
        assert (r["split"], r["drive"]) == (row["split"], row["drive"])
        file = ft.V3 / "training" / (token + ".npz")
        assert sha(file) == checksums[token]
        with np.load(file, allow_pickle=False) as z:
            assert z["token"].item() == token
            paths.append(z["paths"])
            cameras.append(z["x"])
        assert paths[-1][0].tolist() == r["path"]
        i = r["i"]
        hist = log_frames(r["file"])[i-3:i+1]
        assert len(hist) == 4 and hist[-1]["token"] == token
        history.append(original(hist, 3, paths[-1]))
    return dict(token=np.asarray([r["token"] for r in rows]), paths=np.stack(paths),
                camera=np.stack(cameras), history=np.stack(history))


def references():
    files = [ROSTER, Path(ft.__file__), Path(ft.fw.__file__),
             Path(__file__).with_name("value70_train.py"), Path(__file__).with_name("value70_history.py"),
             Path(ft.fw.__file__).with_name("hierarchical_return.py"),
             *[CF / k for k in ("signatures.json", "locked.json", "fitting.json", "fit.pt",
                                "cf_721.pt", "cf_722.pt", "cal.npz", "test.npz")],
             *[LAB / k for k in ("value70-v3/roster.json", "value70-v3/labels.json",
                                  "social70-v2/control.npz", "social70-v2/tail.npz", "social70-v2/tail.json",
                                  "advantage70-v1/norm.npz", "predict70-v1/locked.json",
                                  "peer70-v1/history_grid.npz", "separate70-v1/alignment.npz",
                                  "encoder70-v1/pooled.npz", "horizon70-v1/context.npz")]]
    return {Path(os.path.relpath(p, OUT)).as_posix(): sha(p) for p in files}


def check_sources(rows):
    signed = read(CF / "signatures.json")
    for name in ("locked.json", "fitting.json", "cal.npz", "test.npz"):
        assert sha(CF / name) == signed[name]
    locked = read(CF / "locked.json")
    fit = read(CF / "fitting.json")
    assert ft.SEEDS == SEEDS and locked["fitting"] == signed["fitting.json"]
    assert sha(CF / "fit.pt") == fit["fit"]
    assert fit["refs"] == locked["refs"]
    for path, digest in fit["refs"].items():
        if path.endswith(".py") or path.endswith(("tail.npz", "control.npz", "norm.npz",
                                                   "roster.json", "labels.json", "locked.json")):
            assert sha(CF / path) == digest, path
    tail = read(ft.SOC / "tail.json")
    assert tail["data"] == sha(ft.SOC / "tail.npz")
    drives = {r["drive"] for r in rows if r["split"] == "fit"}
    assert {f["held_out"] for f in tail["folds"]} == drives | {None}
    for f in tail["folds"]:
        assert set(f["train_drives"]) <= drives - {f["held_out"]}
    names = [f"cf_{s}" for s in SEEDS]
    return ft.load_models({name: locked["models"][name] for name in names}), fit["fit_tokens"]


def trace(nets, obs):
    """Observe the real forward pass. No reimplementation of the cell or endpoint."""
    traces, hooks = {}, []
    for name, net in nets.items():
        traces[name] = {}
        for key, layer in (("initial", net.initial), ("hidden", net.first), ("end", net.endpoint)):
            store = traces[name][key] = []
            hooks.append(layer.register_forward_hook(lambda m, x, y, buf=store: buf.append(y.numpy())))
    try:
        # Only request the sealed two-seed CF average from the original forecasting loop.
        with patch.object(ft, "MODES", ("cf",)):
            values = ft.forecast(nets, obs)
    finally:
        for hook in hooks:
            hook.remove()
    parts = []
    for t in traces.values():
        hidden = t["hidden"]
        assert len(hidden) == 4 * len(t["initial"])
        seq = [np.stack(hidden[j:j+4], axis=1).reshape(-1, 25, 4, 64)
               for j in range(0, len(hidden), 4)]
        parts.append(dict(initial=np.concatenate(t["initial"]), hidden=np.concatenate(seq),
                          end=np.concatenate(t["end"])))
    states = {k: np.stack([p[k] for p in parts], axis=axis)
              for k, axis in (("initial", 1), ("hidden", 2), ("end", 2))}
    return states, values


def reproduce(split, tokens, predictions):
    current, future, state = predictions["cf"]
    checks = dict(cf_current_metrics=current, cf_future_metrics=future, cf_state=state)
    for key, (now, tail, _) in predictions.items():
        checks[key + "_now"] = now[..., 0].astype(float)
        checks[key + "_joint"] = ft.fw.backup(checks[key + "_now"], tail[..., 0].astype(float), "cf")
    errors = {}
    with np.load(CF / (split + ".npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"], tokens)
        for key, expected in checks.items():
            actual = z[key]
            errors[key] = float(np.abs(actual - expected).max())
            np.testing.assert_allclose(actual, expected, atol=1.e-6, rtol=0, err_msg=split + "/" + key)
    return errors


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    rows = read(ROSTER)["rows"]
    token = np.array([r["token"] for r in rows])
    assert len(rows) == len(set(token)) == 1149
    nets, fit_tokens = check_sources(rows)
    refs = references()
    print("loading frozen observations", flush=True)
    resources = ft.resources()
    result = {k: np.empty((len(rows), *shape), np.float32) for k, shape in SIZES.items()}
    errors = {}
    for split, count in (("fit", 791), ("cal", 175), ("test", 183)):
        ids = np.flatnonzero([r["split"] == split for r in rows])
        assert len(ids) == count
        if split == "fit":
            np.testing.assert_array_equal(token[ids], fit_tokens)
            # Map the training archive lazily. Only these four observation tensors are indexed.
            cache = torch.load(CF / "fit.pt", map_location="cpu", weights_only=True, mmap=True)
            obs = {k: cache[k] for k in ("context", "first", "x", "action")}
            del cache
        else:
            d = holdout_observations([rows[i] for i in ids])
            np.testing.assert_array_equal(d["token"], token[ids])
            obs, _ = ft.observed(d, resources)
        states, predictions = trace(nets, obs)
        if split != "fit":
            errors[split] = reproduce(split, token[ids], predictions)
        fields = {**{k: v.numpy() for k, v in obs.items()}, **states}
        assert fields.keys() == SIZES.keys()
        for k, a in fields.items():
            assert a.shape == (count, *SIZES[k]) and a.dtype == np.float32 and np.isfinite(a).all(), k
            result[k][ids] = a
        print(split, count, "max forecast error", max(errors.get(split, {}).values(), default=None), flush=True)
    for name, key, field in (("control", "first", "first"), ("tail", "paths", "action")):
        with np.load(ft.SOC / (name + ".npz"), allow_pickle=False) as z:
            a = ft.fw.commands(z[key][ft.get_ids(token, z["token"])])
            np.testing.assert_array_equal(result[field], a)
    OUT.mkdir(exist_ok=True)
    path = OUT / "inputs.npz"
    if not path.exists():
        with path.open("xb") as f:
            np.savez(f, token=token, **result)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == set(SIZES) | {"token"}
        np.testing.assert_array_equal(z["token"], token)
        for k, a in result.items():
            np.testing.assert_array_equal(z[k], a, strict=True)
    meta = dict(source=sha(Path(__file__)), data=sha(path), refs=refs, seeds=SEEDS,
                order="gsroad-v1/roster.json", shapes={k: list(a.shape) for k, a in result.items()},
                forecast_max_abs_error=errors, hidden_seconds=[1, 2, 3, 4],
                provenance=dict(context="Includes the frozen reference plan, shared across candidates.",
                                first="Current-state LQR simulation of each of 25 first-stage plans.",
                                action="Six successor requests forecast from current history. Drive-OOF on fit.",
                                x="Branch features include plan-specific physical and predicted peer descriptors.",
                                end="Output of reach including local x. Hidden GRU states precede this fusion."))
    info = path.with_suffix(".json")
    text = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    if info.exists():
        assert read(info) == json.loads(text)
    else:
        with info.open("x", encoding="utf-8") as f:
            f.write(text)
    print(meta["data"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
