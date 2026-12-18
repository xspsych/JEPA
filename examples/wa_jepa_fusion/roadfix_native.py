"""Post-hoc native scoring of the 24 alternatives to each frozen road-failure case."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""

from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import time
from unittest.mock import patch

from peer_rank_paths import LAB, ROOT, HARD, A, checksum, read, sha
from target70_sim import initialize, ns
import recover70_sim as recovery

OUT=LAB/"roadfix-v1"
DIAGNOSTIC=OUT/"diagnostic"
TARGETS=OUT/"targets.json"
QM=LAB/"failure70-v1"
MARGIN=LAB/"roadmargin-v1"
KEYS=("no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance","traffic_light_compliance")
WORKERS=8


def worker(task):
    with patch.object(recovery,"DEST",DIAGNOSTIC):
        return recovery.worker(task)


def save(path,payload):
    if path.is_file():
        assert path.read_bytes()==payload,path
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as stream:
            stream.write(payload)


def frozen():
    seal=read(QM/"MANIFEST.json")
    files=[QM/"issued.json",QM/"panel/issued.json"]
    for f in files:
        assert seal[f.relative_to(ROOT).as_posix()]==sha(f)
    truth=MARGIN/"hard_cf.csv"
    assert sha(truth)==read(truth.with_suffix(".json"))["data"]
    with truth.open(newline="",encoding="utf-8") as f:
        actual={r["token"]:r for r in csv.DictReader(f)}
    rows={t:r for f in files for t,r in read(f)["rows"].items() if r["panel"]=="hard"}
    tokens=read(TARGETS)["tokens"]
    assert len(set(tokens))==len(tokens)==106
    assert len(rows)==len(actual)==844
    for t in tokens:
        r=rows[t]
        assert r["stage"]==int(actual[t]["stage"]) and len(r["paths"])==25
        assert r["choices"]["history"]["action"]==r["choices"]["cf"]["action"]==int(actual[t]["action"])==0
        assert float(actual[t]["drivable_area_compliance"])==0.
    stages=[HARD/f"stage{j}-cache.json" for j in (1,2)]
    paths={t:HARD/p for f in stages for t,p in read(f)["paths"].items() if t in tokens}
    assert set(paths)==set(tokens) and all(p.is_file() for p in paths.values())
    refs=[*files,QM/"MANIFEST.json",TARGETS,truth,truth.with_suffix(".json"),*stages,
          Path(ns.__file__),Path(recovery.__file__),Path(__file__).with_name("target70_sim.py"),
          A/"reactive_epdms.json"]
    return {t:rows[t] for t in tokens},paths,{p.relative_to(ROOT).as_posix():sha(p) for p in refs}


def cache_index(tokens):
    """Limit reads to the known local native result layout and these tokens only."""
    roots=[p for pattern in ("*/native","*/*/native","*/*/*/native")
           for p in sorted(LAB.glob(pattern)) if not p.is_relative_to(OUT)]
    roots.extend(LAB/"peer-ranking-v5"/k for k in ("hard","additional"))
    index=defaultdict(list)
    for root in roots:
        for folder in root.glob("*/rows"):
            if not folder.parent.name.isdigit():
                continue
            k=int(folder.parent.name)
            if not 1<=k<=24:
                continue
            for f in folder.glob("*.pkl"):
                if f.stem in tokens:
                    index[f.stem,k].append(f)
    return index


def row_file(t,k):
    return DIAGNOSTIC/"native"/str(k)/"rows"/(t+".pkl")


def inspect_record(record,t,stage,digest,cache):
    assert record["prediction_sha256"]==digest and tuple(record["cache_signature"])==ns.signature(cache)
    frame=record["row"]
    assert list(frame.token)==[t] and frame.iloc[0].valid and int(frame.iloc[0].frame_type)==stage
    metrics={key:float(frame.iloc[0][key]) for key in KEYS}
    assert all(math.isfinite(v) and 0<=v<=1 for v in metrics.values())
    return metrics


def prepare(rows,paths):
    candidates=cache_index(rows)
    work=defaultdict(list)
    existing={}
    for t,r in rows.items():
        stage=r["stage"]
        for k,poses in enumerate(r["paths"][1:],1):
            digest=checksum(poses)
            dest=row_file(t,k)
            if dest.exists():
                inspect_record(pickle.loads(dest.read_bytes()),t,stage,digest,paths[t])
                existing[t,k]=dest
                continue
            for f in candidates[t,k]:
                payload=f.read_bytes()
                rec=pickle.loads(payload)
                if rec["prediction_sha256"]!=digest or tuple(rec["cache_signature"])!=ns.signature(paths[t]):
                    continue
                inspect_record(rec,t,stage,digest,paths[t])
                save(dest,payload)
                if rec.get("numeric_repair"):
                    ref=f.parent.parent/"endpoint-repairs"/(t+".json")
                    repair=ref.read_bytes() if ref.exists() else (json.dumps(dict(token=t,**rec["numeric_repair"]))+"\n").encode()
                    save(dest.parent.parent/"endpoint-repairs"/ref.name,repair)
                existing[t,k]=f
                break
            else:
                work[k,stage].append((t,(stage,poses,digest),paths[t]))
    # Spread the cost of each driving scene across workers and actions.
    jobs=[(k,b[i:i+3]) for (k,_),b in work.items() for i in range(0,len(b),3)]
    return jobs,existing


def score(jobs,existing):
    need=sum(len(b) for _,b in jobs)
    assert len(existing)+need==106*24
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
            if now-last>=15 or total==need or total in (3,24,60):
                print("scored",total,need,"seconds",round(now-start,1),"estimated remaining",
                      round((now-start)*(need-total)/total,1),flush=True)
                last=now
    assert total==need


def export(rows,paths,existing,refs,start):
    result=[]
    repairs=[]
    origin=Counter()
    cache_hash=hashlib.sha256()
    for t,r in rows.items():
        for k,poses in enumerate(r["paths"][1:],1):
            f=row_file(t,k)
            payload=f.read_bytes()
            rec=pickle.loads(payload)
            metrics=inspect_record(rec,t,r["stage"],checksum(poses),paths[t])
            if rec.get("numeric_repair"):
                repairs.append([t,k])
            key=existing[t,k].relative_to(LAB).parts[0] if (t,k) in existing else "new"
            origin[key]+=1
            cache_hash.update(hashlib.sha256(payload).digest())
            result.append(dict(token=t,action=k,stage=r["stage"],**metrics))
    assert len(result)==len({(r["token"],r["action"]) for r in result})==2544
    assert all(sha(ROOT/k)==value for k,value in refs.items())
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=("token","action",*KEYS,"stage"),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    csvpath=OUT/"native.csv"
    save(csvpath,stream.getvalue().encode())
    with csvpath.open(newline="",encoding="utf-8") as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in result]
    passing=[r for r in result if min(r[k] for k in KEYS)>=1.-1.e-10]
    summary=dict(windows=len(rows),rows=len(result),reused=len(existing),computed=len(result)-len(existing),
                 hard_pass=len(passing),windows_with_pass=len({r["token"] for r in passing}),
                 failures={k:sum(r[k]<1.-1.e-10 for r in result) for k in KEYS})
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
    rows,paths,refs=frozen()
    jobs,existing=prepare(rows,paths)
    score(jobs,existing)
    export(rows,paths,existing,refs,start)


if __name__=="__main__":
    main()
