"""Freeze unseen OpenScene test drives by name, then extract the four ego telemetry channels."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickle
import re
import tarfile
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FUSION = ROOT / "outputs/wa-jepa-fusion"
OFFICIAL = ROOT / "outputs/wa-jepa-official"
DEST = FUSION / "telemetry-holdout-v1"
ARCHIVE = OFFICIAL / "openscene_metadata_test.tgz"
INDEX = FUSION / "archives/test_index.json"
SALT = "qinmeng-telemetry-holdout-v1|"
LOG = re.compile(r"(\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}_veh-\d+)_\d+_\d+")


def physical(log):
    match = LOG.fullmatch(log)
    if match is None:
        raise ValueError(f"Unexpected log name: {log!r}")
    return match.group(1)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            writer(temp)
        except BaseException:
            temp.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def save_json(path, obj):
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    atomic(path, lambda handle: handle.write(payload))


def sources():
    result = {}
    for path in [FUSION / "panel.json", *sorted(FUSION.glob("panel-*.json"))]:
        result[path.relative_to(ROOT).as_posix()] = sorted({physical(r["log"]) for r in read_json(path)})
    manifest = OFFICIAL / "data/manifest.json"
    result[manifest.relative_to(ROOT).as_posix()] = sorted({physical(s) for s in read_json(manifest)["logs"]})
    # Includes extracted physical drives that did not eventually yield any panel windows.
    for repo in (OFFICIAL, FUSION):
        folder = repo / "data/logs"
        result[folder.relative_to(ROOT).as_posix()] = sorted({physical(p.stem) for p in folder.glob("*.pkl")})
    return result


def member_log(member):
    path = PurePosixPath(member.name)
    if (member.isfile() and member.size > 0 and path.suffix == ".pkl"
            and path.parent.as_posix() == "openscene-v1.1/meta_datas/test"):
        return path.stem
    return None


def allocate():
    # Only the source registry, filenames and tar headers are used for selection.
    source_drives = sources()
    excluded = set().union(*source_drives.values())
    indexed = {log for logs in read_json(INDEX).values() for log in logs}
    available = set()
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            log = member_log(member)
            if log is None:
                continue
            if log in available:
                raise ValueError(f"Repeated archive member: {log}")
            available.add(log)
    candidates = {}
    for log in sorted(indexed & available):
        drive = physical(log)
        if drive not in excluded:
            candidates.setdefault(drive, log)  # First segment by lexical log name.
    priority = lambda drive: hashlib.sha256((SALT + drive).encode("ascii")).hexdigest()
    drives = sorted(candidates, key=lambda drive: (priority(drive), drive))[:24]
    if not drives:
        raise ValueError("No previously unused physical drives available")
    return dict(dataset="OpenScene test metadata; continuous logs (not a navtest token score)",
                archive_sha256=digest(ARCHIVE), index_sha256=digest(INDEX), salt=SALT,
                selection="indexed nonempty archive members; physical SHA-256 order; lexicographically first segment per drive",
                requested=24, indexed_logs=len(indexed), indexed_drives=len({physical(n) for n in indexed}),
                indexed_available_logs=len(indexed & available), excluded_sources=source_drives,
                eligible_drives=len(candidates), excluded_test_drives=sorted({physical(n) for n in indexed & available} & excluded),
                entries=[dict(physical=d, log=candidates[d], priority_sha256=priority(d)) for d in drives])


def extract(frames, log):
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{log}: no frames")
    times = np.asarray([f["timestamp"] for f in frames])
    cmd = np.asarray([f["driving_command"] for f in frames])
    values = np.asarray([f["ego_dynamic_state"] for f in frames], dtype=np.float64)
    n = len(frames)
    if times.shape != (n,) or not np.issubdtype(times.dtype, np.integer) or (times <= 0).any() or (np.diff(times) <= 0).any():
        raise ValueError(f"{log}: invalid timestamps")
    if cmd.shape != (n, 4) or not np.isin(cmd, (0, 1)).all() or not (cmd.sum(axis=1) == 1).all():
        raise ValueError(f"{log}: invalid navigation one-hot commands")
    if values.shape != (n, 4) or not np.isfinite(values).all():
        raise ValueError(f"{log}: invalid ego_dynamic_state")
    return dict(timestamp=times.astype(np.int64), cmd=cmd.argmax(axis=1).astype(np.int8), readings=values)


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    folder = DEST / "telemetry"
    folder.mkdir(exist_ok=True)
    plan = allocate()
    frozen = DEST / "selection.json"
    if frozen.exists() and read_json(frozen) != plan:
        raise ValueError("Frozen selection differs from current registries; investigate before reusing the holdout")
    if not frozen.exists():
        save_json(frozen, plan)
    wanted = {r["log"]: r["physical"] for r in plan["entries"]}
    saved = {}
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            log = member_log(member)
            if log not in wanted:
                continue
            with archive.extractfile(member) as source:
                arrays = extract(pickle.load(source), log)
            path = folder / (log + ".npz")
            atomic(path, lambda handle: np.savez_compressed(handle, **arrays))
            with np.load(path, allow_pickle=False) as check:
                if set(check.files) != set(arrays) or any(not np.array_equal(check[k], v) for k, v in arrays.items()):
                    raise ValueError(f"{log}: telemetry round trip failed")
            saved[log] = dict(physical=wanted[log], log=log, file=path.relative_to(DEST).as_posix(),
                              rows=len(arrays["cmd"]), sha256=digest(path))
    if saved.keys() != wanted.keys():
        raise ValueError("Archive contents changed after the selection was frozen")
    entries = [saved[item["log"]] for item in plan["entries"]]
    manifest = dict(selection_sha256=digest(frozen), timestamp_unit="microsecond",
                    readings=["velocity_x_mps", "velocity_y_mps", "acceleration_x_mps2", "acceleration_y_mps2"],
                    entries=entries)
    save_json(DEST / "manifest.json", manifest)
    print(f"{len(entries)} drives, {sum(item['rows'] for item in entries)} frames; {DEST / 'manifest.json'}")


if __name__ == "__main__":
    run()
