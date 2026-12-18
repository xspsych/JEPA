"""Verify the registered OpenScene recordings and materialize their four camera streams."""
import hashlib
import json
import pickle
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from PIL import Image


REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/wa-jepa-fusion"
RUN = OUT / "continual-openscene-v1"
SCHEDULE = REPO / "refine-logs/wa-jepa-qinmeng/continual-openscene/REPLAY_MANIFEST.json"
CAMS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_B0")
ROOTS = (OUT / "data/images", OUT / "navtrain-camera-road-v1/train-images", RUN / "images")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    pending = file.with_suffix(file.suffix + ".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    pending.replace(file)


def log_frames(entry):
    file = OUT / "data/logs" / (entry["log"] + ".pkl")
    if digest(file) != entry["sha256"]:
        raise ValueError(f"Changed source {file}")
    with file.open("rb") as stream:
        return pickle.load(stream)


def locate(rel):
    return next((r / rel for r in ROOTS if (r / rel).is_file()), None)


def prepare():
    schedule = json.loads(SCHEDULE.read_bytes())
    required = set()
    for entry in schedule["log_order"]:
        frames = log_frames(entry)
        for origin in entry["origins"]:
            frame = frames[origin["frame"]]
            if (frame["token"], frame["timestamp"]) != (origin["token"], origin["cutoff_us"]):
                raise ValueError("Origin differs from registered cutoff")
        required.update(str(f["cams"][cam]["data_path"]) for f in frames for cam in CAMS)
    if len(required) != schedule["distinct_required_camera_paths_in_archives"]:
        raise ValueError("Unexpected camera inventory")
    missing = {rel for rel in required if locate(rel) is None}

    def extract(name):
        count = 0
        with tarfile.open(OUT / "archives" / name, "r|gz") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if parts[:3] != ("openscene-v1.1", "sensor_blobs", "trainval") or len(parts) != 6:
                    continue
                rel = "/".join(parts[3:])
                if rel in missing and member.isfile() and ".." not in parts:
                    file = ROOTS[-1] / rel
                    file.parent.mkdir(parents=True, exist_ok=True)
                    tmp = file.with_suffix(".part")
                    tmp.write_bytes(archive.extractfile(member).read())
                    tmp.replace(file)
                    count += 1
        return count

    if missing:
        with ThreadPoolExecutor(2) as pool:
            print("Extracted by shard", list(pool.map(extract, schedule["camera_archives"])), flush=True)

    def decode(rel):
        file = locate(rel)
        if file is None:
            raise FileNotFoundError(rel)
        with Image.open(file) as im:
            im.load()
            if im.format != "JPEG" or im.mode != "RGB":
                raise ValueError(f"Unexpected camera format {rel}")
            return str(im.size)

    with ThreadPoolExecutor(8) as pool:
        sizes = Counter(pool.map(decode, sorted(required)))
    result = dict(manifest=digest(SCHEDULE), logs=len(schedule["log_order"]), frames=schedule["frames"],
                  full_jpeg_decodes=sum(sizes.values()), resolutions=sizes, missing_at_start=len(missing))
    save(RUN / "input-audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    prepare()
