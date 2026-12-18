"""Allocate fresh OpenScene drives by name and retain only fields needed by the signal trial."""
import hashlib
import json
import math
import pickle
import tarfile
from pathlib import Path, PurePosixPath

from prepare_telemetry_holdout import FUSION, physical, read_json, sources, digest
from fetch_data import FILES, INDEXES


DEST = FUSION / "early-signal-v1"
INDEX = FUSION / "archives/trainval_index.json"
ARCHIVE = FUSION / "archives/openscene_metadata_trainval.tgz"


def save(path, value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        tmp = path.with_suffix(".pending")
        tmp.write_bytes(encoded)
        tmp.replace(path)


def run():
    if digest(INDEX) != INDEXES["trainval"][1]:
        raise ValueError("Index checksum differs")
    excluded = set().union(*sources().values())
    for key, logs in read_json(FUSION/"braking-response-v1/split.json").items():
        if key in ("train", "calibration", "evaluation"):
            excluded.update(physical(log) for log in logs)
    logs = sorted({log for shard in read_json(INDEX).values() for log in shard})
    candidates = {}
    for log in logs:
        if physical(log) not in excluded:
            candidates.setdefault(physical(log), log)
    salt = "qinmeng-early-signal-v1|"
    ordered = sorted(candidates, key=lambda drive: hashlib.sha256((salt+drive).encode()).hexdigest())
    chosen = {candidates[d]:d for d in ordered[:48]}
    assert len(chosen) == 48
    save(DEST/"selection.json", dict(protocol=digest(DEST/"PROTOCOL.md"), source=digest(Path(__file__)),
         index=digest(INDEX), salt=salt, eligible=len(candidates), excluded=sorted(excluded), logs=chosen))
    print("Frozen", len(chosen), "physical drives out of", len(candidates), flush=True)
    archive_hash = FILES[ARCHIVE.name]
    if digest(ARCHIVE) != archive_hash:
        raise ValueError("Archive checksum differs")
    (DEST/"frames").mkdir(exist_ok=True)
    counts = {}
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.suffix != ".pkl" or name.stem not in chosen
                    or name.parent.as_posix() != "openscene-v1.1/meta_datas/trainval"):
                continue
            with archive.extractfile(member) as source:
                frames = pickle.load(source)
            output = []
            for f in frames:
                w,x,y,z = map(float, f["ego2global_rotation"])
                output.append(dict(t=int(f["timestamp"]), token=f["token"],
                    xy=[float(x) for x in f["ego2global_translation"][:2]],
                    yaw=math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)), route=list(map(str,f["roadblock_ids"])),
                    lights=[[str(k),bool(v)] for k,v in f["traffic_lights"]],
                    v=float(f["ego_dynamic_state"][0]), a=float(f["ego_dynamic_state"][2])))
            if len({f["map_location"] for f in frames}) != 1:
                raise ValueError("City changed within a log")
            path = DEST/"frames"/(name.stem+".json")
            save(path, dict(city=frames[0]["map_location"], frames=output))
            counts[name.stem] = dict(frames=len(output), hash=digest(path))
    if set(counts) != set(chosen):
        raise ValueError(f"Missing chosen archive members: {set(chosen)-counts.keys()}")
    save(DEST/"manifest.json", dict(selection=digest(DEST/"selection.json"), archive=archive_hash, logs=counts))
    print("Prepared",sum(v["frames"] for v in counts.values()),"frames", flush=True)


if __name__ == "__main__":
    run()
