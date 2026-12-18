"""Re-evaluate the alternative velocity update on exactly the same v2 links."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/wa-jepa-fusion/mem70-speed"
V2=OUT.parent/"mem70-v2"


def cache():
    import numpy as np
    from mem70_cache import sm,load,read,sha,poses,MARGIN
    from roadmargin_issue import save
    with load(V2/"cache.npz") as z,load(V2/"speed_check.npz") as v:
        np.testing.assert_array_equal(z["token"],v["token"])
        d={k:z[k] for k in z.files}
        tracks=v["tracks"]
    np.testing.assert_array_equal(d["tracks"][:,:,2:10],tracks[:,:,2:10])
    np.testing.assert_array_equal(d["tracks"][:,:,12:14],tracks[:,:,12:14])
    valid=tracks[:,:,13]==0
    np.testing.assert_allclose(d["tracks"][:,:,:2][valid],tracks[:,:,:2][valid],atol=1.e-5)
    corners=poses(d["token"],1149)
    d["dynamic"]=np.concatenate([sm.query(tracks[i:i+64],corners[i:i+64]) for i in range(0,len(tracks),64)])
    d["tracks"]=tracks
    dest=OUT/"cache.npz"
    if (OUT/"locked.json").exists():
        raise FileExistsError("Sealed model")
    if dest.exists():
        with np.load(dest) as old:
            assert set(d)==set(old.files)
            for k in d:
                np.testing.assert_array_equal(d[k],old[k])
    else:
        with dest.open("xb") as f:
            np.savez_compressed(f,**d)
    refs={Path(os.path.relpath((V2/k).resolve(),OUT)).as_posix():v for k,v in read(V2/"cache.json")["refs"].items()}
    for path in (V2/"cache.json",V2/"speed_check.npz",Path(__file__),Path(__file__).with_name("mem70_speed_check.py")):
        refs[Path(os.path.relpath(path,OUT)).as_posix()]=sha(path)
    refs["PROTOCOL.md"]=sha(OUT/"PROTOCOL.md")
    import json
    meta=dict(source=sha(Path(__file__)),data=sha(dest),refs=refs)
    (OUT/"cache.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


def main_worker(job):
    from mem70_score import adapter
    recovery=adapter.scoring.native.recovery
    with patch.object(recovery,"DEST",OUT):
        return recovery.worker(job)


def panel_worker(job):
    from mem70_score import adapter
    recovery=adapter.scoring.native.recovery
    with patch.object(recovery,"DEST",OUT/"panel"):
        return recovery.worker(job)


def run(mode):
    if mode=="cache":
        cache()
    elif mode in ("train","issue","eval"):
        import mem70_v2 as stage
        with patch.object(stage,"OUT",OUT):
            stage.main()
    elif mode=="verify":
        import mem70_verify_actions as verifier
        with patch.multiple(verifier,OUT=OUT,REFS={}):
            verifier.main()
    elif mode=="score":
        import mem70_score as scorer
        with patch.multiple(scorer,OUT=OUT,main_worker=main_worker,panel_worker=panel_worker):
            scorer.run("both")
    elif mode=="report":
        import mem70_v2_report as summary
        with patch.object(summary,"OUT",OUT),patch.object(summary.train,"OUT",OUT):
            summary.main()
    else:
        raise ValueError(mode)


if __name__=="__main__":
    run(sys.argv[1])
