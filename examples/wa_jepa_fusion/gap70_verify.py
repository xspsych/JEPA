"""Read-only consistency checks and group sensitivities for the independent FPD trial."""
from pathlib import Path
import argparse
import ast
import csv
import json
import re
import numpy as np
from peer_rank_paths import read, sha, checksum, LAB, ROOT
from gap70_issue import OUT, ARMS, REF

CODE=Path(__file__).resolve().parent


def verify_refs(base,refs):
    for k,digest in refs.items():
        assert sha(base/k)==digest,k


def table(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return {r["token"]:{k:float(v) for k,v in r.items() if k!="token"} for r in csv.DictReader(f)}


def check():
    from gap70_compare import compare
    from navhard_score import split
    issue=read(OUT/"issued.json")
    protocol=read(OUT/"protocol.json")
    replay=read(OUT/"replay.json")
    assert issue["protocol"]==sha(OUT/"protocol.json")
    assert protocol["version"]==checksum(protocol["identity"])
    assert protocol["identity"]["source"]==sha(CODE/"gap70_issue.py")
    assert protocol["identity"]["archive"]==sha(REF/"issued.json")
    assert protocol["identity"]["prior"]==sha(LAB/"failure70-v1/issued.json")
    assert replay["source"]==sha(CODE/"gap70_replay.py")
    verify_refs(OUT,replay["sources"])
    for k,f in (("risk","risk"),("comparison","compare"),("probe","probe")):
        item=read(OUT/(k+".json"))
        verify_refs(OUT,item["refs"])
        assert item["source"]==sha(CODE/("gap70_"+f+".py"))
    upper=read(OUT/"ceiling.json")
    verify_refs(ROOT,upper["refs"])
    original=read(REF/"issued.json")["rows"]
    assert len(original)==550 and set(issue["rows"])==set(original)
    for t,r in issue["rows"].items():
        assert r==read(OUT/"trajectories"/(t+".json"))
        assert r["token"]==t and r["version"]==protocol["version"]
        assert r["paths"]["full"]==original[t]["poses"] and r["stage"]==original[t]["stage"]
    with (OUT/"groups.csv").open(encoding="utf-8-sig") as f:
        groups=list(csv.DictReader(f))
    with (REF/"groups.csv").open(encoding="utf-8-sig") as f:
        old=list(csv.DictReader(f))
    assert len(groups)==len(old)==22
    for a,b in zip(groups,old,strict=True):
        assert all(a[k]==b[k] for k in ("left","right","windows","fold"))
        assert abs(float(a["full"])-float(b["FPD"]))<1.e-8
    comp=read(OUT/"comparison.json")
    scores=replay["results"]["all"]
    vectors={}
    for k in ARMS:
        x=np.array([float(g[k]) for g in groups])
        np.testing.assert_allclose(x,scores[k]["details"],rtol=0,atol=1.e-8)
        assert abs(x.mean()-scores[k]["score"])<1.e-8
        vectors[k]=x
    y=np.array([g["cf"] for g in comp["groups"]])
    assert abs(y.mean()-comp["means"]["cf"])<1.e-8
    assert abs(y[:8].mean()-upper["actual"]["cf"])<1.e-8
    assert abs(vectors["full"][:8].mean()-upper["actual"]["fpd"])<1.e-8
    assert abs(sum(v for k,v in comp["means"].items() if k.startswith("metric_"))+
               comp["means"]["weight"]-comp["means"]["gap"])<1.e-8
    summary={}
    full=vectors["full"]
    indices=np.random.default_rng(851).integers(0,len(full),size=(20000,len(full)))
    for k,x in {**vectors,"cf":y}.items():
        d=full-x
        summary[k]=dict(score=float(x.mean()),gap=float(d.mean()),wins=int((d>1.e-8).sum()),
            losses=int((d< -1.e-8).sum()),minimum_loo=float((d.sum()-d.max())/21),
            interval=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
        print(k,*(round(z,4) for z in (x.mean(),d.mean(),summary[k]["minimum_loo"])),
              summary[k]["wins"],summary[k]["losses"],scores[k]["hard_pass"] if k in ARMS else "")
    mapping=split()[1]
    roster={(g["left"],g["right"]):mapping[g["left"],g["right"]] for g in groups}
    actual=table("full")
    for k in ("pool_score","pool_gen","pool_both"):
        flags=set(replay["endpoint_repairs"][k])|set(replay["endpoint_repairs"]["full"])
        avg,_,_,pair=compare(table(k),actual,roster,scores[k],scores["full"],flags)
        summary[k]["decomposition"]=avg
        summary[k]["unflagged"]=pair["excluding_numeric_repairs"]
        print(k, [round(avg[t],3) for t in ("first","weight","next","metric_drivable_area_compliance",
                 "metric_no_at_fault_collisions")],summary[k]["unflagged"])
    contrasts={"interaction":full-vectors["pool_gen"]-vectors["pool_score"]+vectors["pool_both"],
               "score_drop_minus_gen_drop":vectors["pool_gen"]-vectors["pool_score"]}
    for name,d in contrasts.items():
        summary[name]=dict(mean=float(d.mean()),interval=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
        print(name,summary[name])
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    summary=check()
    path=OUT/"MANIFEST.json"
    files=[*CODE.glob("gap70_*.py")]
    for file in files:
        ast.parse(file.read_text(encoding="utf-8"))
    if args.seal:
        assert (OUT/"RESULTS.md").is_file() and not path.exists()
        (OUT/"paired.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    if path.exists() or args.seal:
        assert read(OUT/"paired.json")==summary
        for link in re.findall(r'\]\(([^)]+)\)',(OUT/"RESULTS.md").read_text(encoding="utf-8")):
            assert (OUT/link).resolve().is_file(),link
        files.extend(f for f in OUT.rglob("*") if f.is_file() and f!=path)
        lock={f.relative_to(ROOT).as_posix():sha(f) for f in sorted(files)}
        if args.seal:
            with path.open("x",encoding="utf-8") as f:
                json.dump(lock,f,indent=2)
        assert read(path)==lock
        print("Verified",len(lock),"files")


if __name__=="__main__":
    main()
