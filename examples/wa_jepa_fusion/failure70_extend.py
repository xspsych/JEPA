"""Reproduce previously unavailable logged-branch WA labels, only for failed anchors."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import tarfile

from peer_rank_paths import LAB, read

OLD=LAB/"value70-v3"
DEST=LAB/"failure70-v1/extension"
RAW=LAB/"raw-signal-census-v1/cohort.json"
CAMS=("CAM_L0","CAM_F0","CAM_R0","CAM_B0")
IMAGES=DEST/"images"
ROOTS=(LAB/"data/images",LAB/"navtrain-camera-road-v1/train-images",
       LAB.parent/"wa-jepa-official/data/images",LAB/"navhard-local-v1/data/original-sensors",
       *LAB.glob("*/images"),*LAB.glob("*/*/images"),IMAGES)
SPLITS=("fit","cal","test")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,obj):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


@lru_cache(3)
def frames(file):
    return pickle.loads(Path(file).read_bytes())


def photos(r):
    seq=frames(r["file"])
    start=r["i"]+8
    return [f["cams"][cam]["data_path"] for f in seq[start-3:start+1] for cam in CAMS]


def resolve(key):
    return next((p/key for p in ROOTS if (p/key).is_file()),None)


def stage_one(job):
    shard,paths,expected=job
    file=LAB/"archives"/f"openscene_sensor_trainval_camera_{shard}.tgz"
    assert digest(file)==expected
    waiting=set(paths)
    with tarfile.open(file,"r|gz") as f:
        for entry in f:
            rel=PurePosixPath(entry.name)
            if not entry.isfile() or rel.parts[:3]!=("openscene-v1.1","sensor_blobs","trainval"):
                continue
            key="/".join(rel.parts[3:])
            if key not in waiting:
                continue
            assert len(rel.parts)==6 and ".." not in rel.parts
            dest=(IMAGES/key).resolve()
            assert dest.is_relative_to(IMAGES.resolve())
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".part")
            tmp.write_bytes(f.extractfile(entry).read())
            tmp.replace(dest)
            waiting.remove(key)
            if not waiting:
                break
    if waiting:
        raise FileNotFoundError(sorted(waiting))
    print("shard",shard,"verified",len(paths),"images",flush=True)


def stage():
    import numpy as np
    roster=read(OLD/"roster.json")
    meta=read(OLD/"labels.json")
    assert meta["roster"]==digest(OLD/"roster.json") and roster["cohort"]==digest(RAW)
    assert len(set.union(*(set(roster["split"][s]) for s in SPLITS)))==sum(len(roster["split"][s]) for s in SPLITS)==19
    raw=read(RAW)
    selected=[]
    cover=defaultdict(set)
    missing=defaultdict(set)
    controls=[]
    counts=Counter()
    seen=set()
    for r in roster["samples"]:
        t=r["token"]
        assert r["drive"] in roster["split"][r["split"]]
        file=OLD/"training"/(t+".npz")
        assert digest(file)==meta["files"][t]
        with np.load(file,allow_pickle=False) as z:
            assert str(z["token"])==t
            h=z["metrics"][:,:4]
            if h[0].min()>=1.-1.e-10:
                continue
            if z["valid_next"]:
                if r["split"] in seen:
                    continue
                controls.append(t)
                seen.add(r["split"])
            else:
                assert r["next_path"] is None
                selected.append(t)
                counts[r["split"]]+=1
        i=r["i"]
        f=frames(r["file"])
        assert f[i]["token"]==t and i+18<len(f) and f[i+8]["roadblock_ids"]
        assert all(400000<f[j+1]["timestamp"]-f[j]["timestamp"]<550000 for j in range(i-3,i+18))
        assert raw["logs"][r["log"]]["sha"]==digest(r["file"])
        shard=raw["logs"][r["log"]]["shard"]
        for key in photos(r):
            cover[shard].add(key)
            if resolve(key) is None:
                missing[shard].add(key)
    assert counts=={"fit":23,"cal":5,"test":2} and len(controls)==3
    print("new",counts,"missing",{k:len(v) for k,v in missing.items()},flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(stage_one,[(s,keys,raw["archive_hashes"][str(s)]) for s,keys in missing.items()]))
    images={key:digest(resolve(key)) for keys in cover.values() for key in sorted(keys)}
    save(DEST/"images.json",dict(tokens=selected,controls=controls,counts=dict(counts),images=images,
              roster=meta["roster"],labels=digest(OLD/"labels.json"),cohort=digest(RAW)))
    print("sealed",len(images),"camera files",flush=True)


def selected():
    panel=read(DEST/"images.json")
    assert panel["roster"]==digest(OLD/"roster.json") and panel["labels"]==digest(OLD/"labels.json")
    assert panel["cohort"]==digest(RAW)
    samples={r["token"]:r for r in read(OLD/"roster.json")["samples"]}
    for token in panel["controls"]+panel["tokens"]:
        yield samples[token],token in panel["controls"]


def forecast():
    import wa_raw_census as source
    nav=source.native()
    from navhard_qinmeng_data import original_packet
    panel=read(DEST/"images.json")
    assert all(digest(resolve(k))==v for k,v in panel["images"].items())
    assert read(RAW)["checkpoint"]==read(OLD/"roster.json")["checkpoint"]
    agent=source.init_agent(nav)
    sensor=agent.get_sensor_config()
    assert not agent.requires_scene
    preds={}
    with nav.torch.inference_mode():
        for j,(r,ctrl) in enumerate(selected()):
            seq=frames(r["file"])
            t=r["token"]
            i=r["i"]+8
            assert set(photos(r))<=panel["images"].keys()
            packet=original_packet(seq[i-3:i+1],3,sensor,ROOTS)
            assert len(packet.ego_statuses)==len(packet.cameras)==4
            path=agent.compute_trajectory(packet).poses
            assert path.shape==(8,3) and nav.np.isfinite(path).all()
            if ctrl:
                assert r["next_token"]==seq[i]["token"]
                nav.np.testing.assert_array_equal(path,r["next_path"])
            if j==0:
                nav.np.testing.assert_array_equal(path,agent.compute_trajectory(packet).poses)
            preds[t]=dict(next_token=seq[i]["token"],next_path=path.tolist(),
                          history=[f["token"] for f in seq[i-3:i+1]],split=r["split"],control=ctrl)
            if ctrl or j%10==0:
                print("WA",j+1,t,"control",ctrl,flush=True)
    save(DEST/"forecasts.json",dict(samples=preds,inputs=digest(DEST/"images.json"),
               source=digest(Path(source.__file__)),checkpoint=read(RAW)["checkpoint"],seed=1))
    print("verified WA forecasts",len(preds),flush=True)
    del agent
    nav.torch.cuda.empty_cache()


def score():
    import value70_labels as labels
    labels.start()
    np=labels.np
    prior=read(OLD/"labels.json")
    assert prior["code"]==digest(Path(labels.__file__)) and list(labels.METRICS)==prior["metrics"]
    pred=read(DEST/"forecasts.json")
    assert pred["inputs"]==digest(DEST/"images.json")
    out={}
    controls=[]
    records={}
    max_error=0.
    for j,(r,ctrl) in enumerate(selected()):
        t=r["token"]
        seq=frames(r["file"])
        i=r["i"]
        item=pred["samples"][t]
        assert item["split"]==r["split"] and item["next_token"]==seq[i+8]["token"]
        assert item["history"]==[f["token"] for f in seq[i+5:i+9]] and ctrl==item["control"]
        next_path=np.asarray(item["next_path"])
        file=OLD/"training"/(t+".npz")
        assert digest(file)==prior["files"][t]
        with np.load(file,allow_pickle=False) as z:
            assert ctrl==bool(z["valid_next"])
            paths=z["paths"]
            np.testing.assert_array_equal(paths[0],r["path"])
            now,states,err=labels.evaluate_now(labels.cache_for(seq,i),paths,ctrl)
            np.testing.assert_allclose(now,z["metrics"],rtol=0,atol=1.e-7)
            max_error=max(max_error,err,float(abs(now-z["metrics"]).max()))
            tail=labels.evaluate_next(labels.cache_for(seq,i+8),states,next_path)
            assert tail.shape==(25,6,8) and np.isfinite(tail).all()
            if ctrl:
                np.testing.assert_allclose(tail,z["tail"],rtol=0,atol=1.e-7)
                max_error=max(max_error,float(abs(tail-z["tail"]).max()))
                controls.append(t)
                print("native verified control",t,flush=True)
                continue
        name=DEST/(t+".npz")
        tmp=name.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f,token=t,split=r["split"],next_token=item["next_token"],valid_next=True,
                    paths=paths,metrics=now,next_path=next_path,tail=tail)
        tmp.replace(name)
        out[t]=digest(name)
        records[t]=dict(split=r["split"],drive=r["drive"],next_token=item["next_token"],
                        repairable=bool((now[1:,:4].min(1)>=1.-1.e-10).any()))
        if j%5==0:
            print("native",j+1,flush=True)
    totals={s:sum(v["split"]==s for v in records.values()) for s in SPLITS}
    recovered={s:sum(v["split"]==s and v["repairable"] for v in records.values()) for s in SPLITS}
    assert totals=={"fit":23,"cal":5,"test":2} and recovered=={"fit":19,"cal":5,"test":2}
    refs=["images.json","forecasts.json","../../value70-v3/labels.json","../../value70-v3/roster.json",
          "../../../../examples/wa_jepa_fusion/value70_labels.py","../../../../examples/wa_jepa_fusion/wa_raw_census.py",
          "../../../../examples/wa_jepa_fusion/navhard_qinmeng_data.py"]
    save(DEST/"summary.json",dict(files=out,records=records,counts=totals,repairable=recovered,controls=controls,
             source=digest(Path(__file__)),refs={f:digest(DEST/f) for f in refs},max_control_error=max_error,
             metrics=prior["metrics"],checkpoint=pred["checkpoint"],seed=1,
             note="Labels only. Frozen WA was run on the four actual camera observations ending at i+8, then its path and five modifications were propagated from each simulated endpoint. Logged traffic only."))
    print("sealed native",totals,recovered,"control error",max_error,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--phase",choices=("stage","forecast","score","all"),default="all")
    args=cli.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"summary.json").exists():
        raise FileExistsError("Sealed extension")
    if args.phase=="all":
        for name in ("stage","forecast","score"):
            subprocess.run([sys.executable,"-B",str(Path(__file__)),"--phase",name],check=True)
    else:
        {"stage":stage,"forecast":forecast,"score":score}[args.phase]()
