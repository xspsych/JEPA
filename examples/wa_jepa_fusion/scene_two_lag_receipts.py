"""Retrieve only the camera receipts of the previously signed shadow-panel targets."""
import numpy as np

from scene_io import log_frames, native
from scene_memory_probe import image_path, obs_path
from scene_reality import target_hist
from scene_replay import TASK_STEPS
from scene_two_lag_cases import DEST, extract_images
from scene_two_lag_trial import publications, streams

DIRECTORY = DEST/"shadow-cameras"


def locate(rel):
    original = image_path(rel)
    return original if original.is_file() else DIRECTORY/rel


def prepare():
    issued = publications()
    wanted = {}
    for stream,seq in streams():
        if not stream.startswith("shadow"):
            continue
        for row in seq:
            entry = issued[stream,row["token"]]
            frames = log_frames(row["log"])
            for h in TASK_STEPS:
                if any(np.argmax(f["driving_command"])!=entry["cmd"] for f in frames[row["index"]+1:row["index"]+h+1]):
                    continue
                hist = target_hist(row,h)
                if not obs_path({"token":hist[-1]["token"]}).exists():
                    wanted.setdefault(row["shard"],set()).update(f["cams"][c]["data_path"] for f in hist for c in native.CAMS)
    extract_images(wanted,"test",locate,DIRECTORY)
    print("Matched shadow camera receipts ready",flush=True)


if __name__=="__main__":
    prepare()
