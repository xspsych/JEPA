"""Repeat the fixed-predictor history test on the two association variants."""
from unittest.mock import patch
import mem70_placebo as probe
import mem70_train as training

if __name__=="__main__":
    for folder in ("mem70-v2","mem70-speed"):
        out=training.OUT.parent/folder
        with patch.object(training,"OUT",out),patch.object(probe,"OUT",out):
            if not (out/"placebo.json").exists():
                print(folder,flush=True)
                probe.run()
