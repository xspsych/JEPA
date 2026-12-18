"""Extract offline vehicle supervision exclusively from the frozen V3 navtrain logs."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "outputs/wa-jepa-fusion"
V3 = LAB / "value70-v3"
OUT = LAB / "social70-v2"
NAVTRAIN = (ROOT / "outputs/wa-jepa-official/navsim-v2.2/navsim/planning/script/config/"
            "common/train_test_split/scene_filter/navtrain.yaml")
COHORT = LAB / "raw-signal-census-v1/cohort.json"
CURRENT = 3
STEPS = 20
RADIUS = 80.


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def roster():
    # Read only the navtrain whitelist. Do not initialize the benchmark evaluator.
    sys.path.append(str(ROOT / "outputs/wa-jepa-official/runtime"))
    try:
        import yaml
    finally:
        sys.path.pop()
    allowed = yaml.safe_load(NAVTRAIN.read_bytes())
    logs, tokens = set(allowed["log_names"]), set(allowed["tokens"])
    plan = read(V3 / "roster.json")
    previous = read(V3 / "labels.json")
    check(plan["complete"] and previous["roster"] == sha(V3 / "roster.json"), "V3 roster mismatch")
    check(sha(COHORT) == plan["cohort"], "Source cohort mismatch")
    manifest = read(COHORT)["logs"]
    rows = plan["samples"]
    check(len(rows) == previous["rows"] == 1149, "Incomplete V3 inputs")
    check({r["log"] for r in rows} == set(manifest) <= logs, "Invalid source log")
    found = {r["token"] for r in rows}
    check(len(found) == len(rows) and found == set(previous["files"]) <= tokens, "Invalid navtrain token")
    split = plan["split"]
    check(set(split) == {"fit", "cal", "test"}, "Unexpected split")
    check(len(set().union(*split.values())) == sum(map(len, split.values())) == 19, "Drive overlap")
    for r in rows:
        drive = "_".join(r["log"].split("_")[:2])
        check(drive == r["drive"] and drive in split[r["split"]], "Split mismatch")
    return rows, manifest


def vehicles(frame):
    ann = frame["anns"]
    out = {}
    for name, track, raw in zip(ann["gt_names"], ann["track_tokens"], ann["gt_boxes"], strict=True):
        if name != "vehicle":
            continue
        check(track and str(track) not in out, "Missing or repeated vehicle identity")
        box = np.asarray(raw, float)[[0, 1, 6, 3, 4]]
        check(np.isfinite(box).all() and min(box[3:]) > 0., "Invalid vehicle box")
        out[str(track)] = box
    return out


def extract(frames, actors, row):
    i = row["i"]
    start = i - CURRENT
    window = frames[start:start + STEPS]
    check(start >= 0 and len(window) == STEPS and window[CURRENT]["token"] == row["token"],
          "Missing or shifted timeline")
    check(all(f["log_name"] == row["log"] for f in window), "Window crosses logs")
    check(all(a["sample_next"] == b["token"] and b["sample_prev"] == a["token"]
              for a, b in zip(window, window[1:])), "Broken frame links")
    us = np.asarray([f["timestamp"] for f in window], np.int64)
    gaps = np.diff(us)
    check(np.all((400000 < gaps) & (gaps < 550000)), "Gap in navtrain window")
    dt = (us - us[CURRENT]) / 1.e6

    # Eligibility is set at t=0 alone. Later disappearance never removes an example.
    tracks = [k for k, v in actors[i].items() if np.linalg.norm(v[:2]) <= RADIUS]
    visible = np.zeros((len(tracks), STEPS), bool)
    raw = np.zeros((len(tracks), STEPS, 5), float)
    for t in range(STEPS):
        observed = actors[start + t]
        for j, key in enumerate(tracks):
            if key in observed:
                raw[j, t] = observed[key]
                visible[j, t] = True
    check(visible[:, CURRENT].all(), "Current vehicle has no geometry")
    if not tracks:
        return tracks, raw, visible, dt, 0.

    # Match the V3 planar convention: ego +x forward, +y left, quaternion wxyz.
    xy = np.asarray([f["ego2global_translation"][:2] for f in window], float)
    q = np.asarray([f["ego2global_rotation"] for f in window], float)
    length = np.linalg.norm(q, axis=1, keepdims=True)
    check((length > 1.e-12).all() and np.isfinite(xy).all(), "Invalid ego pose")
    w, x, y, z = (q / length).T
    yaw = np.arctan2(2*(w*z-x*y), 1-2*(y*y+z*z))
    shift = xy - xy[CURRENT]
    delta = yaw - yaw[CURRENT]
    center = (raw[..., 0] + 1j*raw[..., 1])*np.exp(1j*delta)
    center += (shift[:, 0] + 1j*shift[:, 1])*np.exp(-1j*yaw[CURRENT])
    angle = raw[..., 2] + delta
    boxes = np.stack([center.real, center.imag, np.arctan2(np.sin(angle), np.cos(angle)),
                      raw[..., 3], raw[..., 4]], axis=-1)
    boxes[~visible] = 0.

    # Independently reconstruct world coordinates using the logged transform matrices.
    matrix = np.stack([f["ego2global"] for f in window])
    angle2 = np.arctan2(-matrix[:, 0, 1], matrix[:, 0, 0])
    c, s = np.cos(angle2), np.sin(angle2)
    rot = np.stack((c, -s, s, c), axis=1).reshape(STEPS, 2, 2)
    original = np.einsum("tij,ntj->nti", rot, raw[..., :2]) + matrix[:, :2, 3]
    restored = boxes[..., :2] @ rot[CURRENT].T + matrix[CURRENT, :2, 3]
    dxy = np.linalg.norm((restored-original)[visible], axis=-1)
    turn = (boxes[..., 2]+angle2[CURRENT]-raw[..., 2]-angle2)[visible]
    error = float(dxy.max())
    check(error < 1.e-7 and np.abs(np.arctan2(np.sin(turn), np.cos(turn))).max() < 1.e-10,
          "Vehicle world-frame reconstruction failed")
    check(np.array_equal(boxes[..., 3:], raw[..., 3:]), "Vehicle size changed")
    return tracks, boxes, visible, dt, error


def main():
    rows, manifest = roster()
    by_log = defaultdict(list)
    for j, row in enumerate(rows):
        by_log[row["log"]].append((j, row))
    extracted = {}
    for log, samples in by_log.items():
        src = Path(manifest[log]["file"]).resolve()
        check(src.is_relative_to(LAB) and src.stem == log and
              all(Path(r["file"]).resolve() == src for _, r in samples), "V3 source mismatch")
        data = src.read_bytes()
        check(hashlib.sha256(data).hexdigest() == manifest[log]["sha"], "Unverified source log")
        frames = pickle.loads(data)
        indices = {r["i"] + t - CURRENT for _, r in samples for t in range(STEPS)}
        actors = {i: vehicles(frames[i]) for i in indices}
        for j, r in samples:
            extracted[j] = extract(frames, actors, r)
        del frames, actors, data

    entries = [extracted[i] for i in range(len(rows))]
    counts = np.asarray([len(e[0]) for e in entries])
    token = np.repeat([r["token"] for r in rows], counts)
    track = np.asarray([k for e in entries for k in e[0]])
    boxes = np.concatenate([e[1] for e in entries])
    valid = np.concatenate([e[2] for e in entries])
    dt = np.repeat(np.stack([e[3] for e in entries]), counts, axis=0)
    n = len(track)
    check(len(set(zip(token, track, strict=True))) == n, "Duplicate identity in window")
    check(boxes.shape == (n, STEPS, 5) and valid.shape == dt.shape == (n, STEPS), "Invalid dimensions")
    check(np.isfinite(boxes).all() and not boxes[~valid].any(), "Unmasked or nonfinite vehicle")
    check((dt[:, CURRENT] == 0.).all() and valid[:, CURRENT].all(), "Missing current vehicle")
    subsets = {}
    for split in ("fit", "cal", "test"):
        included = np.asarray([r["split"] == split for r in rows])
        mask = np.repeat(included, counts)
        subsets[split] = dict(windows=int(included.sum()), empty=int((counts[included] == 0).sum()),
                              rows=int(mask.sum()), tracks=len(set(track[mask])),
                              complete_history=int(valid[mask, :CURRENT+1].all(1).sum()),
                              complete_trajectory=int(valid[mask].all(1).sum()),
                              valid_by_time=valid[mask].sum(0).tolist())

    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "truth.npz"
    with dest.open("wb") as stream:
        np.savez_compressed(stream, token=token, track=track, boxes=boxes, valid=valid, dt=dt)
    with np.load(dest, allow_pickle=False) as saved:
        for key, array in zip(("token", "track", "boxes", "valid", "dt"),
                              (token, track, boxes, valid, dt), strict=True):
            check(np.array_equal(saved[key], array), "Archive round-trip failed")
    meta = dict(scope="Offline labels only. All splits are V3 navtrain. No inference input.",
                rows=n, windows=len(rows), splits=subsets, radius_m=RADIUS,
                current=CURRENT, offsets=list(range(-CURRENT, STEPS-CURRENT)),
                track_source="anns.track_tokens within one logfile",
                coordinates="V3 planar current ego rear axle, x forward, y left",
                fields=["x_m", "y_m", "yaw_rad", "length_m", "width_m"],
                missing="boxes are zero where valid is false. dt always reports relative seconds.",
                empty_tokens=[r["token"] for r, k in zip(rows, counts, strict=True) if k == 0],
                max_roundtrip_m=max(e[4] for e in entries),
                min_step_s=float(np.diff(dt).min()), max_step_s=float(np.diff(dt).max()),
                source=sha(Path(__file__)), data=sha(dest), roster=sha(V3 / "roster.json"),
                labels=sha(V3 / "labels.json"), cohort=sha(COHORT), navtrain=sha(NAVTRAIN),
                logs={log: manifest[log]["sha"] for log in by_log})
    (OUT / "truth.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(n, "vehicle windows", len(rows), "anchors", subsets, "max error", meta["max_roundtrip_m"])


if __name__ == "__main__":
    main()
