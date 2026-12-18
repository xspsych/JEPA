"""Verify model provenance, isolation, past-only inference, sealed actions and reports for this trial."""
from functools import lru_cache
from pathlib import Path
import ast
import json
import hashlib
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/wa-jepa-fusion/failure70-v1"
CODE=Path(__file__).resolve().parent


def read(name):
    return json.loads((OUT/(name+".json")).read_bytes())


@lru_cache(None)
def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def refs(folder,entries):
    for name,digest in entries.items():
        f=(folder/name).resolve()
        assert sha(f)==digest,f


def check_predictions():
    import torch
    from threadpoolctl import threadpool_limits
    from failure70_train import (load_models, resources, observed, forecast, predictions,
                                 checked, BASE, old, tv, fw)
    from failure70_issue import panels
    from failure70_summary import replay
    locked = read("locked")
    roster = read("../value70-v3/roster")
    seen = set()
    drives = set()
    for name,n in (("fit",791),("cal",175),("test",183)):
        samples = [x for x in roster["samples"] if x["split"] == name]
        tokens = {x["token"] for x in samples}
        logs = {x["drive"] for x in samples}
        assert len(samples) == len(tokens) == n and not seen & tokens
        assert len(logs) == (13 if name == "fit" else 3) and not drives & logs
        assert logs == set(roster["split"][name])
        drives.update(logs)
        actual = read("fitting")["fit_tokens"] if name == "fit" else checked(OUT/(name+".npz"))["token"]
        assert len(actual) == n and set(actual) == tokens
        seen.update(tokens)
    assert len(seen)==1149
    total = 0
    torch.set_num_threads(3)
    with threadpool_limits(limits=1,user_api="blas"):
        nets = load_models(locked["models"])
        res = resources()
        train = old.load_train()
        for name,n in (("cal",175),("test",183),("predicted",708),("panel/predicted",294)):
            saved = checked(OUT/(name+".npz"))
            added = name.startswith("panel")
            if name in train:
                d = train[name]
            else:
                d, _, _, prior, _ = panels(added)
                np.testing.assert_array_equal(saved["prior"], prior)
                assert not seen & set(d["token"]) and len(set(d["token"])) == n
                seen.update(d["token"])
            obs,wa = observed(d,res,added)
            outputs = forecast(nets,obs)
            base = checked(BASE/(name+".npz"))
            pred = predictions(d["token"],outputs,base,wa)
            assert set(pred)==set(saved)-{"prior"}
            for k,v in pred.items():
                np.testing.assert_array_equal(saved[k],v,err_msg=name+" "+k)
            np.testing.assert_array_equal(saved["risk"],np.maximum(base["joint_risk"],wa))
            q = saved["cf_current_metrics"][...,0].astype(float)
            f = saved["cf_future_metrics"][...,0].astype(float)
            for k,tail in (("cf",f),("shuffle",np.roll(f,7,axis=1)),("now",np.ones_like(f)),
                           ("shared",f.mean(1,keepdims=True))):
                np.testing.assert_array_equal(saved[k+"_now"], q)
                np.testing.assert_array_equal(saved[k+"_joint"], q[...,None]*tail)
            if name=="cal":
                for k,cut in locked["cuts"].items():
                    opt=fw.propose(d["paths"],pred[k+"_joint"],pred["risk"])
                    assert tv.calibrate(opt,d["hard"],d["q"][:,:,0])==cut
            if name.endswith("predicted"):
                tag="panel" if added else ""
                issued=read("panel/issued" if added else "issued")
                count,edits=replay(OUT/tag,issued["rows"],tag)
                assert count==n*len(issued["arms"])
                total+=count
            print("exact replay",name,n,flush=True)
    assert len(seen)==2151 and total==read("summary")["checks"]==19332
    return total


def verify_files():
    files = [*CODE.glob("failure70_*.py"),ROOT/"tests/test_failure70.py",ROOT/"qinmeng_worldmodel/failure_world.py"]
    for f in files:
        ast.parse(f.read_text(encoding="utf-8"))
    for name in ("locked","fitting","summary","probe","trace","states","physics","extension/summary",
                 "branch/sealed","issued","panel/issued"):
        refs((OUT/name).parent,read(name)["refs"])
    refs(OUT,read("signatures"))
    for name,script in (("states","states"),("summary","summary"),("trace","trace"),("probe","probe"),
                        ("physics","physics_probe"),("extension/summary","extend")):
        assert read(name)["source"]==sha(CODE/("failure70_"+script+".py")),name
    for name in ("","panel/"):
        score=read(name+"results")
        assert score["failure_source"]==sha(CODE/"failure70_score.py")
        assert score["issued"]==sha(OUT/(name+"issued.json"))
        assert score["groups_csv"]==sha(OUT/(name+"groups.csv"))
        for k,v in read(name+"issued")["gate"].items():
            assert v["threshold"]==read("summary")["gate"][k]["threshold"]
    for name,n in (("branch/sealed",345),("extension/summary",30)):
        folder=(OUT/name).parent
        records=read(name)["files"]
        assert len(records)==n
        for t,h in records.items():
            assert sha(folder/(t+".npz"))==h
    assert sha(OUT/"states.npz")==read("states")["data"]
    assert sha(OUT/"physics.md")==read("physics")["report"]
    assert sha(OUT/"test.npz")==read("test")["data"]
    assert sha(OUT/"locked.json")==read("test")["locked"]
    lock=read("locked")
    assert sha(OUT/"fitting.json")==lock["fitting"]
    assert sha(OUT/"fit.pt")==read("fitting")["fit"]
    assert sha(OUT/"cal.npz")==lock["cal"]
    for k,v in lock["models"].items():
        assert sha(OUT/v["path"])==v["sha"] and read(k)==v
    assert len(lock["models"])==8
    for f in OUT.rglob("*.md"):
        for name in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding="utf-8")):
            assert (f.parent/name).resolve().is_file(),name
    return files


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true",help="Create the manifest once, after writing the report")
    args=parser.parse_args()
    files=verify_files()
    total=check_predictions()
    files.extend(f for f in OUT.rglob("*") if f.is_file() and f.name!="MANIFEST.json")
    hashes={f.relative_to(ROOT).as_posix():sha(f) for f in sorted(files)}
    path=OUT/"MANIFEST.json"
    if path.exists():
        assert read("MANIFEST")==hashes
    elif args.seal:
        assert (OUT/"RESULTS.md").is_file()
        with path.open("x",encoding="utf-8") as f:
            f.write(json.dumps(hashes,indent=2)+"\n")
    print("verified",total,"decisions",len(hashes),"files",sha(path) if path.exists() else "preflight")


if __name__=="__main__":
    main()
