"""Post-hoc only. Audit already sealed cf actions from read-only native row caches."""
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"]=""
from failure70_score import HISTORY, OUT as QM
from query70_score import scoring, HISTORY as MAIN_PREVIOUS
from query70_panel_score import PREVIOUS as PANEL_PREVIOUS
from peer_rank_paths import HARD, LAB, ROOT, read, sha, checksum

OUT=LAB/"roadmargin-v1"
GAP=LAB/"gap70-v1"
KEYS=scoring.native.panel.HARD_KEYS
CSV=OUT/"hard_cf.csv"
META=OUT/"hard_cf.json"


def summary(rows):
    return dict(windows=len(rows),hard_pass=sum(min(r[k] for k in KEYS)>=1.-1.e-10 for r in rows),
                failed={k:sum(r[k]<1.-1.e-10 for r in rows) for k in KEYS})


def fetch(suffix,cache,qm,seal):
    folder=QM/suffix
    for f in (folder/"issued.json",folder/"results.json"):
        assert seal[f.relative_to(ROOT).as_posix()]==sha(f)
    issued=read(folder/"issued.json")
    result=read(folder/"results.json")
    assert result["issued"]==sha(folder/"issued.json") and result["primary"]=="cf"
    cf=result["results"]["all"]["cf"]
    rows={t:r for t,r in issued["rows"].items() if r["panel"]=="hard"}
    assert len(rows)==(294 if suffix else 550)
    if not suffix:
        assert rows.keys()==qm.keys()
    counts=Counter()
    records=[]
    native=scoring.native
    with patch.object(native,"DEST",folder):
        for t,r in rows.items():
            k=r["choices"]["cf"]["action"]
            assert k==cf["actions"].get(t,0) and 0<=k<25
            stage=r["stage"]
            assert stage in (0,1)
            # Same lookup order and endpoint-repair exclusions as concat70_score.score_panel.
            if suffix:
                others=[p/"panel" for p in HISTORY
                        if not (p/"panel/native"/str(k)/"endpoint-repairs"/(t+".json")).is_file()]
                sources=(PANEL_PREVIOUS,*others)
            else:
                sources=(*HISTORY,*MAIN_PREVIOUS)
            digest=checksum(r["paths"][k]) if k else r["source"]
            with patch.object(scoring,"HISTORY",sources):
                hit=scoring.hard_row(t,k,stage,digest,cache[t],counts)
            if hit is None:
                raise ValueError(("Missing verified native cache",t,k))
            assert len(hit)==1 and hit.iloc[0].token==t and int(hit.iloc[0].frame_type)==stage
            item=dict(token=t,stage=stage,action=k)
            for name in KEYS:
                value=float(hit.iloc[0][name])
                assert math.isfinite(value) and 0.<=value<=1.
                if not suffix:
                    assert abs(value-float(qm[t][name]))<1.e-10,(t,name)
                item[name]=value
            records.append(item)
    report=summary(records)
    assert report["hard_pass"]==cf["hard_pass"] and sum(counts.values())==len(records)
    return records,dict(**report,cache_hits=dict(counts),verified_qm_rows=0 if suffix else len(records))


def save(path,payload):
    if path.exists():
        assert path.read_bytes()==payload,path
    else:
        with path.open("xb") as stream:
            stream.write(payload)


def main():
    seal=read(QM/"MANIFEST.json")
    gap=read(GAP/"comparison.json")["refs"]
    for key in ("qm.csv","../failure70-v1/issued.json","../failure70-v1/results.json"):
        assert sha(GAP/key)==gap[key]
    with (GAP/"qm.csv").open(encoding="utf-8-sig",newline="") as stream:
        primary=list(csv.DictReader(stream))
    qm={r["token"]:r for r in primary}
    assert len(qm)==len(primary)==550
    caches=[HARD/f"stage{j}-cache.json" for j in (1,2)]
    paths={t:HARD/p for f in caches for t,p in read(f)["paths"].items()}
    scoring.native.initialize()
    records=[]
    parts={}
    for suffix in ("","panel"):
        rows,parts[suffix or "main"]=fetch(suffix,paths,qm,seal)
        records.extend(rows)
    assert len(records)==len({r["token"] for r in records})==844
    overall=summary(records)
    assert overall["hard_pass"]==523
    stages={str(j):summary([r for r in records if r["stage"]==j]) for j in (0,1)}
    assert [p["windows"] for p in stages.values()]==[68,776]
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=("token","stage","action",*KEYS),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    OUT.mkdir(exist_ok=True)
    save(CSV,buf.getvalue().encode("utf-8"))
    with CSV.open(encoding="utf-8",newline="") as stream:
        loaded=list(csv.DictReader(stream))
    assert loaded==[{k:str(v) for k,v in r.items()} for r in records]
    refs=[QM/"MANIFEST.json",GAP/"comparison.json",GAP/"qm.csv",*caches,
          *(QM/d/f for d in ("","panel") for f in ("issued.json","results.json")),
          *(Path(__file__).with_name(name+"_score.py") for name in
            ("failure70","concat70","query70","query70_panel","distill70","rank70","value70"))]
    report=dict(source=sha(Path(__file__)),data=sha(CSV),policy="failure70-v1/cf",
                usage="Post-hoc audit of selected actions only. Excluded from policy inputs.",
                refs={p.relative_to(ROOT).as_posix():sha(p) for p in refs},
                **overall,parts=parts,stage=stages,keys=KEYS,
                rule="All four native components >= 1 - 1e-10, unweighted window counts.")
    save(META,(json.dumps(report,indent=2,allow_nan=False)+"\n").encode("utf-8"))
    print("Verified",overall,"by panel",parts,"by stage",stages,"sha",report["data"],flush=True)


if __name__=="__main__":
    main()
