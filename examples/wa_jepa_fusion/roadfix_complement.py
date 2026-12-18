"""Post-hoc native audit of the other free CF road exits. No new policy inputs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import time
from unittest.mock import patch

import roadfix_native as native
from roadfix_native import LAB,ROOT,HARD,QM,MARGIN,WORKERS,KEYS,ns,A,initialize,checksum,read,sha,save

OUT=native.OUT/"complement"
DIAGNOSTIC=OUT/"diagnostic"
TARGETS=OUT/"targets.json"
ADV=LAB/"advantage70-v1"


def bind():
    import numpy as np
    previous=read(native.TARGETS)
    assert all(sha(LAB/k)==v for k,v in previous["refs"].items())
    assert sha(Path(__file__).with_name("roadfix_targets.py"))==previous["source"]
    assert sha(Path(native.__file__))==read(native.OUT/"native.json")["source"]
    seal=read(QM/"MANIFEST.json")
    truth=MARGIN/"hard_cf.csv"
    assert sha(truth)==read(MARGIN/"MANIFEST.json")["hashes"][truth.name]
    with truth.open(newline="",encoding="utf-8") as f:
        actual={r["token"]:r for r in csv.DictReader(f)}
    assert len(actual)==844
    rows={}
    excluded=[]
    refs=[native.TARGETS,truth,MARGIN/"MANIFEST.json",QM/"MANIFEST.json"]
    for d in ("","panel"):
        f=QM/d/"issued.json"
        assert seal[f.relative_to(ROOT).as_posix()]==sha(f)
        roster=read(f)["rows"]
        p=ADV/d/"predicted.npz"
        assert sha(p)==read(ADV/d/"issued.json")["refs"][p.name]
        refs.extend([f,p])
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["token"],list(roster))
            wa=z["wa_risk"][:,1:,1]
            assert np.isfinite(wa).all() and wa.shape==(len(roster),24)
            blocked=(wa>.05).all(1)
        for i,(t,r) in enumerate(roster.items()):
            if r["panel"]!="hard":
                continue
            assert r["stage"]==int(actual[t]["stage"]) and len(r["paths"])==25
            if r["choices"]["history"]["action"]!=0 or float(actual[t]["drivable_area_compliance"])>=1.-1.e-10:
                continue
            assert r["choices"]["cf"]["action"]==int(actual[t]["action"])==0,t
            if blocked[i]:
                excluded.append(t)
            else:
                rows[t]=r
    assert len(rows)==40 and excluded==previous["tokens"] and len(excluded)==106
    assert set(rows).isdisjoint(excluded)
    packet=dict(tokens=list(rows),refs={p.relative_to(LAB).as_posix():sha(p) for p in refs},
                source=sha(Path(__file__)),purpose="Diagnostic only. Complementary 40 free road failures, actions 1 to 24.")
    save(TARGETS,(json.dumps(packet,indent=2,allow_nan=False)+"\n").encode())
    stages=[HARD/f"stage{j}-cache.json" for j in (1,2)]
    paths={t:HARD/p for f in stages for t,p in read(f)["paths"].items() if t in rows}
    assert rows.keys()==paths.keys() and all(p.is_file() for p in paths.values())
    refs.extend([TARGETS,*stages,Path(ns.__file__),Path(native.__file__),Path(native.recovery.__file__),
                 Path(__file__).with_name("target70_sim.py"),A/"reactive_epdms.json"])
    return rows,paths,{p.relative_to(ROOT).as_posix():sha(p) for p in refs}


def worker(task):
    with patch.object(native,"DIAGNOSTIC",DIAGNOSTIC):
        return native.worker(task)


def score(jobs,existing):
    need=sum(len(b) for _,b in jobs)
    assert len(existing)+need==40*24
    print("verified cached",len(existing),"missing",need,"workers",WORKERS,flush=True)
    if not jobs:
        return
    start=last=time.monotonic()
    total=0
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=initialize) as pool:
        tasks={pool.submit(worker,job):len(job[1]) for job in jobs}
        for task in as_completed(tasks):
            count=task.result()
            assert count==tasks[task]
            total+=count
            now=time.monotonic()
            if now-last>=15 or total==need:
                print("scored",total,need,"seconds",round(now-start,1),flush=True)
                last=now
    assert total==need


def export(rows,paths,existing,refs,start):
    records=[]
    origin=Counter()
    repairs=[]
    cache_hash=hashlib.sha256()
    for t,r in rows.items():
        for k,poses in enumerate(r["paths"][1:],1):
            payload=native.row_file(t,k).read_bytes()
            cache_hash.update(hashlib.sha256(payload).digest())
            rec=pickle.loads(payload)
            metrics=native.inspect_record(rec,t,r["stage"],checksum(poses),paths[t])
            records.append(dict(token=t,action=k,stage=r["stage"],**metrics))
            if rec.get("numeric_repair"):
                repairs.append([t,k])
            origin[existing[t,k].relative_to(LAB).parts[0] if (t,k) in existing else "new"]+=1
    assert len(records)==len({(r["token"],r["action"]) for r in records})==960
    assert all(sha(ROOT/k)==value for k,value in refs.items())
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=("token","action",*KEYS,"stage"),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    csvpath=OUT/"native.csv"
    save(csvpath,stream.getvalue().encode())
    with csvpath.open(newline="",encoding="utf-8") as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in records]
    passing=[r for r in records if min(r[k] for k in KEYS)>=1.-1.e-10]
    summary=dict(windows=len(rows),rows=len(records),reused=len(existing),computed=len(records)-len(existing),
                 hard_pass=len(passing),windows_with_pass=len({r["token"] for r in passing}),
                 failures={k:sum(r[k]<1.-1.e-10 for r in records) for k in KEYS})
    report=dict(source=sha(Path(__file__)),data=sha(csvpath),targets=sha(TARGETS),refs=refs,
                **summary,keys=KEYS,workers=WORKERS,origins=dict(origin),numeric_repairs=repairs,
                stage=dict(Counter(r["stage"] for r in rows.values())),seconds=time.monotonic()-start,
                cache="diagnostic/native/{action}/rows/{token}.pkl",cache_sha256_of_row_hashes=cache_hash.hexdigest(),
                order="Target order, then action 1 through 24. Native component scores, no group weighting.",
                usage="Post-hoc counterfactual audit only. Never use these labels to choose a trajectory.")
    save(OUT/"native.json",(json.dumps(report,allow_nan=False,indent=2)+"\n").encode())
    print("verified",summary,"seconds",round(report["seconds"],1),flush=True)


def main():
    start=time.monotonic()
    if (OUT/"native.json").exists():
        raise FileExistsError("Preserve existing audit")
    initialize()
    runtime=read(A/"reactive_epdms.json")["source_sha256"]
    for f in (ns.SPLITS/"navhard_two_stage.yaml",ns.CFG/"pdm_scoring/scorer/pdm_scorer.yaml",
              ns.CFG/"common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml",Path(ns.official.__file__)):
        assert sha(f)==runtime[f.name],f
    rows,paths,refs=bind()
    # The shared cache finder excludes native.OUT, i.e. all roadfix-v1 results.
    with patch.object(native,"DIAGNOSTIC",DIAGNOSTIC):
        jobs,existing=native.prepare(rows,paths)
        assert all(not f.is_relative_to(native.OUT) or f.is_relative_to(DIAGNOSTIC) for f in existing.values())
        score(jobs,existing)
        export(rows,paths,existing,refs,start)


if __name__=="__main__":
    main()
