"""Attach the original BGR histograms and visibility flags to frozen observation slots."""
import json
from pathlib import Path

import mem70_objects as obs
from mem70_objects import ROOT, SOC, DATA, META, read, sha, np

OUT = obs.OUT / "association"


def extract(path, info, stats):
    # Replay the original filter and ordering. Match each occupied slot to one
    # source row by the exact ten encoded fields, within the same exposure only.
    tokens, times, slots, actual = obs.encode(path, info)
    assert stats == actual
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key] for key in (*obs.KEYS, "color")}
    hist, flags = d["color"], d["edge"]
    assert hist.shape == (len(flags), 24) and hist.dtype == np.float32
    assert flags.dtype == np.bool_ and np.isfinite(hist).all() and (hist >= 0).all()
    np.testing.assert_allclose(hist.astype(float).reshape(-1, 3, 8).sum(2), 1./3, rtol=0., atol=1.e-7)
    boxes = d["box"].astype(float)
    lo, hi = boxes[:, :2], boxes[:, 2:]
    raw = np.column_stack((obs.sr.centers(d), d["score"], d["kind"], d["cam"],
                           (lo+hi)/2., hi-lo, np.ones(len(hist)))).astype(slots.dtype)
    mask = slots[..., 9] == 1
    indices = np.full(mask.shape, -1, dtype=np.int64)
    for i, bounds in enumerate(d["offsets"]):
        for frame, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            lookup = {raw[k].tobytes(): k for k in range(a, b)}
            assert len(lookup) == b-a, "Ambiguous source detections"
            for j in np.flatnonzero(mask[i, frame]):
                indices[i, frame, j] = lookup.pop(slots[i, frame, j].tobytes())
    np.testing.assert_array_equal(indices >= 0, mask)
    selected = indices[mask]
    assert len(np.unique(selected)) == len(selected) == stats["retained"]
    np.testing.assert_array_equal(raw[selected], slots[mask])
    color = np.zeros((*mask.shape, hist.shape[1]), dtype=hist.dtype)
    edge = np.zeros_like(mask)
    color[mask], edge[mask] = hist[selected], flags[selected]
    assert int(edge.sum()) == stats["retained_flagged_edge"]
    return tokens, times, slots, color, edge


def main():
    meta = read(META)
    main_meta, panel_meta = SOC/"detect.json", SOC/"panel/vision.json"
    sources = [SOC/"detect.npz", SOC/"panel/detect.npz"]
    refs = {p.relative_to(ROOT).as_posix(): h for p, h in (
        (META, sha(META)), (DATA, meta["data"]), (Path(obs.__file__).resolve(), meta["source"]))}
    for path in (*sources, main_meta, panel_meta, Path(obs.sr.__file__).resolve(),
                 Path(__file__).with_name("social70_detect.py").resolve()):
        key = path.relative_to(ROOT).as_posix()
        refs[key] = meta["refs"][key]
    assert all(sha(ROOT/k) == v for k, v in refs.items())
    assert meta["fields"] == list(obs.FIELDS)
    main_info, panel_info = read(main_meta), read(panel_meta)
    assert sha(sources[0]) == main_info["data"] == panel_info["source"]["detect"]
    assert sha(sources[1]) == panel_info["detect"]
    parts = [extract(path, info, meta["sources"][name]) for path, info, name in
             zip(sources, (main_info, panel_info), ("main", "panel"), strict=True)]
    source, time, encoded, color, edge = (np.concatenate(pair) for pair in zip(*parts, strict=True))
    with np.load(DATA, allow_pickle=False) as z:
        token, objects, timestamps = z["token"], z["objects"], z["time"]
    index = {t: i for i, t in enumerate(source)}
    assert len(index) == len(source) == len(token) == len(set(token)) == 2151
    order = np.asarray([index[t] for t in token])
    np.testing.assert_array_equal(source[order], token)
    np.testing.assert_array_equal(time[order], timestamps)
    np.testing.assert_array_equal(encoded[order], objects)
    color, edge = color[order], edge[order]
    mask = objects[..., 9] == 1
    assert color.shape == (2151, 4, 16, 24) and edge.shape == mask.shape == color.shape[:-1]
    assert not color[~mask].any() and not edge[~mask].any()
    mass_error = float(np.abs(color[mask].astype(float).sum(1)-1.).max())
    assert mass_error < 1.e-6 and mask.sum() == meta["coverage"]["retained"]
    assert all(sha(ROOT/k) == v for k, v in refs.items())
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT/"appearance.npz"
    outputs = dict(token=token, color=color, edge=edge)
    if not dest.exists():
        with dest.open("xb") as stream:
            np.savez_compressed(stream, **outputs)
    with np.load(dest, allow_pickle=False) as z:
        assert set(z.files) == set(outputs)
        for k, v in outputs.items():
            assert z[k].dtype == v.dtype
            np.testing.assert_array_equal(z[k], v)
    report = dict(source=sha(Path(__file__)), data=sha(dest), refs=refs,
                  shapes={k: list(v.shape) for k, v in outputs.items()},
                  dtypes={k: str(v.dtype) for k, v in outputs.items()},
                  color_dim=color.shape[-1], color_range=[float(color[mask].min()), float(color[mask].max())],
                  max_color_mass_error=mass_error, retained=int(mask.sum()), flagged_edge=int(edge.sum()),
                  missing=int((~mask).sum()), windows=len(token), fields_verified=list(obs.FIELDS),
                  order="Identical token, exposure and slot order to mem70-v1/objects.npz. Empty slots zero.",
                  color="Original float32 central 70% BGR histogram, 8 bins per channel. Joint mass 1.",
                  edge="Original visibility flag. Clipping, bottom occlusion or inconsistent projected scale.",
                  scope="Past and current detector outputs only. No labels, identities or future observations.")
    meta_file = dest.with_suffix(".json")
    if meta_file.exists():
        assert read(meta_file) == report
    else:
        with meta_file.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("verified", color.shape, report["color_range"], int(mask.sum()), int(edge.sum()), report["data"])


if __name__ == "__main__":
    main()
