"""Post-hoc study: retain WA actions and require both risk checks on every proposed addition."""
from pathlib import Path
import os
import json
import argparse
import subprocess
import sys
from unittest.mock import patch
from peer_rank_paths import LAB,read,sha

BASE=LAB/"separate70-v1"
OUT=BASE/"guard"
ARMS=("split","no_ego","no_actors","joint","split_wa","delta")
ANCHORS=("baseline","dual48_h192","single48_h192","dual48_h192_mean")
PRIMARY="no_actors_guard"


def issue(added):
    import numpy as np
    folder=BASE/("panel" if added else "")
    target=OUT/("panel" if added else "")
    target.mkdir(exist_ok=True,parents=True)
    sig=read(BASE/"signatures.json")
    assert sig["panel/issued.json" if added else "issued.json"]==sha(folder/"issued.json")
    prior=read(folder/"issued.json")
    assert all(sha(folder/k)==v for k,v in prior["refs"].items())
    rows=prior["rows"]
    with np.load(folder/"predicted.npz",allow_pickle=False) as z:
        assert list(z["token"])==list(rows)
        risk={name:z[name+"_now"][:,:,1:5].max(-1) for name in ("baseline",*ARMS)}
        saved=z["prior"]
    gate={name:dict(changes=0,veto=0,eligible=0) for name in ARMS}
    controls=(*ANCHORS,"combined_repair") if added else ANCHORS
    for i,r in enumerate(rows.values()):
        old=r["choices"]
        anchor=old["baseline"]["action"]
        picks={k:old[k] for k in controls}
        for name in ARMS:
            option=old[name]["action"]
            action=anchor
            if anchor==0 and option!=0:
                gate[name]["eligible"]+=1
                if max(risk["baseline"][i,option],risk[name][i,option])<=.05:
                    action=option
                    gate[name]["changes"]+=1
                else:
                    gate[name]["veto"]+=1
            assert not saved[i] or action==saved[i]
            picks[name+"_guard"]=dict(action=action)
        r["choices"]=picks
    files=[folder/"issued.json",folder/"predicted.npz",BASE/"signatures.json",BASE/"locked.json",
           OUT/"PROTOCOL.md",Path(__file__)]
    refs={Path(os.path.relpath(f.resolve(),target)).as_posix():sha(f) for f in files}
    record=dict(rows=rows,arms=list(picks),refs=refs,gate=gate)
    if (target/"issued.json").exists():
        assert read(target/"issued.json")["rows"]==record["rows"]
    (target/"issued.json").write_text(json.dumps(record,allow_nan=False,separators=(",",":")),encoding="utf-8")
    print(added,gate,flush=True)


def main_worker(job):
    import separate70_score as runner
    with patch.object(runner.wide.native.recovery,"DEST",OUT):
        return runner.wide.native.recovery.worker(job)


def panel_worker(job):
    import separate70_score as runner
    with patch.object(runner.wide.native.recovery,"DEST",OUT/"panel"):
        return runner.wide.native.recovery.worker(job)


def score():
    import separate70_score as runner
    with patch.multiple(runner,OUT=OUT,HISTORY=(BASE,*runner.HISTORY),PRIMARY=PRIMARY,
                        main_worker=main_worker,panel_worker=panel_worker):
        runner.run()


def summarize():
    import csv
    from encoder70_summary import confirm,paired
    a,old=confirm(OUT)
    b,extra=confirm(OUT/"panel")
    results={}
    for arm in ("baseline",*[k+"_guard" for k in ARMS]):
        left,right=[r["results"]["all"][arm] for r in (a,b)]
        values=left["details"]+right["details"]
        d,e=[r["comparisons"][arm]["baseline"] for r in (a,b)]
        compare=paired(values,a["results"]["all"]["baseline"]["details"]+b["results"]["all"]["baseline"]["details"])
        results[arm]=dict(first22=left["score"],next12=right["score"],hard=sum(values)/len(values),
             regular=a["results"]["regular"][arm]["score"],shard=a["results"]["shard"][arm]["score"],
             hard_loss=len(d["lost"]["all"])+len(e["lost"]["all"]),ordinary_loss=len(d["lost"]["regular"])+len(d["lost"]["shard"]),
             changed=len(left["changed"])+len(right["changed"]),full=left["hard_pass"]+right["hard_pass"],
             delta=compare["delta"],wins=compare["wins"],ties=compare["ties"],losses=compare["losses"],
             loo=compare["loo"],lo=compare["ci95"][0],hi=compare["ci95"][1])
        r=results[arm]
        r["passes"]=r["delta"]>1.e-8 and r["hard_loss"]==r["ordinary_loss"]==0 and min(d["ordinary_delta"].values())>=-1.e-8
        print(arm,*(round(r[k],5) for k in ("hard","regular","shard","hard_loss","ordinary_loss","loo")),r["passes"])
    with (OUT/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["arm",*results["baseline"]])
        w.writeheader()
        for name,r in results.items():
            w.writerow(dict(arm=name,**r))
    refs={n:sha(OUT/n) for n in ("summary.csv","results.json","panel/results.json","issued.json","panel/issued.json","PROTOCOL.md")}
    (OUT/"summary.json").write_text(json.dumps(dict(scores=results,refs=refs,source=sha(Path(__file__))),
                                               allow_nan=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--part",default="all",choices=("all","issue","score","summary"))
    part=cli.parse_args().part
    if part=="issue":
        for added in (False,True):
            issue(added)
    elif part=="score":
        score()
    elif part=="summary":
        summarize()
    else:
        for step in ("issue","score","summary"):
            subprocess.run([sys.executable,"-B",__file__,"--part",step],check=True)
