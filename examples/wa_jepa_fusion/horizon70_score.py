"""Isolated native caches for the WA-to-hierarchy study."""
from pathlib import Path
from unittest.mock import patch
import distill70_score as scoring

OUT=scoring.LAB/"horizon70-v1"
V6=scoring.OUT


def batch(job):
    with patch.object(scoring.native.recovery,"DEST",OUT):
        return scoring.native.recovery.worker(job)


if __name__=="__main__":
    with patch.object(scoring,"OUT",OUT),patch.object(scoring,"HISTORY",(V6,*scoring.HISTORY)), \
            patch.object(scoring,"score_batch",batch):
        scoring.main()
    data=scoring.read(OUT/"results.json")
    data.update(source=scoring.sha(Path(__file__)),engine=scoring.sha(Path(scoring.__file__)))
    scoring.ns.write_json(OUT/"results.json",data)
