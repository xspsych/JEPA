"""Download a fixed, size-selected panel from the official OpenScene dataset."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2] / "outputs/wa-jepa-fusion/archives"
FILES = {
    "openscene_metadata_trainval.tgz": "193138ac68b29d977d4438a95dfda35a07ff4ad3efb1800b3ee47d6e1dcb3764",
    "openscene_sensor_trainval_camera/openscene_sensor_trainval_camera_146.tgz": "86a20b3ef6a5b1e2e3841a1d02dc0aafc1e2aec8c75b3a8172715df7ad7e99a9",
    "openscene_sensor_trainval_camera/openscene_sensor_trainval_camera_144.tgz": "84646ce5ded6196754c81137f4ad205f0d98ce4f0bc1f5e11b5121dfcc444e17",
    "openscene_sensor_test_camera/openscene_sensor_test_camera_19.tgz": "c13da2ba74d77c85a847b0a5767b524ce793d7f45021cc520c3aa46c45860c16",
    "openscene_sensor_test_camera/openscene_sensor_test_camera_25.tgz": "ed3c301fea5c95731cd2ea1146bca5f8157ecb6dd4e6edb24ea1b927d57bdebb",
    "openscene_sensor_test_camera/openscene_sensor_test_camera_15.tgz": "95aee422d6129bc51ef4f99b6e1049b2d86d0e0b33587fa925259949fdcbb5ef",
    "openscene_sensor_test_camera/openscene_sensor_test_camera_29.tgz": "d60b46a46318cf34254b48905b862fb2fc43d4f25d1e6aa43f105fd562242361",
}
INDEXES={
    "trainval":("0-199","52ee3d5eb7c4b7e3681bea6fe410458d3b30a2c8d480ac9882d6c6f5a6039bf2"),
    "test":("0-31","6238064929e9f69fe4efc07f8a3c583810829506324ce241da16ba6a94650d6a"),
}

def indexes():
    base="https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/"
    for split,(suffix,sha) in INDEXES.items():
        dest=ROOT/f"{split}_index.json"
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==sha:
            continue
        data=requests.get(base+f"openscene_sensor_{split}_{suffix}.json?download=true",timeout=30)
        data.raise_for_status()
        assert hashlib.sha256(data.content).hexdigest()==sha
        dest.write_bytes(data.content)

def get(item):
    name, expected = item
    dest = ROOT / Path(name).name
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() == expected:
                return
    url = "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/" + name
    tmp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            sha = hashlib.sha256()
            with requests.get(url,params={"download":"true","attempt":attempt},stream=True,timeout=(20,90)) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in response.iter_content(2**20):
                        out.write(chunk)
                        sha.update(chunk)
            if sha.hexdigest() != expected:
                raise IOError("SHA mismatch for " + name)
            tmp.replace(dest)
            print("Verified", dest.name, dest.stat().st_size, flush=True)
            return
        except requests.RequestException as exc:
            if attempt == 2:
                raise
            print(dest.name, type(exc).__name__, "retry", flush=True)

if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    indexes()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get,FILES.items()))
