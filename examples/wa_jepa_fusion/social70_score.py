"""Evaluate the locked social planning panels with the existing native scorer."""
from pathlib import Path
from unittest.mock import patch
from horizon70_score import scoring,V6,OUT as H

OUT=H.parent/"social70-v2"


def batch(job):
    with patch.object(scoring.native.recovery,"DEST",OUT):
        return scoring.native.recovery.worker(job)


if __name__=="__main__":
    previous=(H/"contrast",H/"repair",H,V6,*scoring.HISTORY)
    with patch.object(scoring,"OUT",OUT),patch.object(scoring,"HISTORY",previous), \
            patch.object(scoring,"score_batch",batch):
        scoring.main()
    data=scoring.read(OUT/"results.json")
    data.update(source=scoring.sha(Path(__file__)),engine=scoring.sha(Path(scoring.__file__)))
    scoring.ns.write_json(OUT/"results.json",data)
