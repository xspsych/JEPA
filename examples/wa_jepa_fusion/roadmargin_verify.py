"""Recheck sealed actions, native metrics, timings and forecast attrition. No score fitting."""
from pathlib import Path
import csv
import json
import numpy as np
from roadmargin_issue import OUT, BASE, GS, read, sha, save, fw
from roadmargin_report import results


def attrition():
    rows={r["token"]:r for r in csv.DictReader((OUT/"windows.csv").read_text().splitlines())}
    axes=read(GS/"labels_wide.json")["hard_fields"]
    risk=[]
    gaps=[]
    for tag in ("","panel"):
        issue=read(OUT/tag/"issued.json")
        for path,h in issue["refs"].items():
            assert sha(OUT/tag/path)==h,path
        original=BASE/tag/"predicted.npz"
        previous=BASE.parent/"advantage70-v1"/tag/"predicted.npz"
        with np.load(original) as src,np.load(previous) as old:
            np.testing.assert_array_equal(list(issue["rows"]),old["token"])
            np.testing.assert_array_equal(src["token"],old["token"])
            both=np.stack((old["wa_risk"],old["joint_risk"]),1)
            np.testing.assert_array_equal(both.max(1),src["risk"])
            for j,(t,r) in enumerate(issue["rows"].items()):
                if t in rows and rows[t]["road_failure"]=="1" and r["choices"]["history"]["action"]==0:
                    risk.append(both[j,:,1:,:])
                    if rows[t]["gap"]:
                        gaps.append(float(rows[t]["gap"]))
    accepted=np.asarray(risk)<=fw.LIMIT
    clear=accepted.all((1,3)).any(1)
    assert len(clear)==146 and clear.sum()==len(gaps)==29 and min(gaps)>.05
    # Count every independently sufficient blocker. Counts can overlap.
    stopped=~clear
    blocked=accepted[stopped]
    per_head={}
    for j,key in enumerate(("WA","student")):
        veto=~blocked[:,j].any(1)
        per_head[key]=dict(no_candidate=int((~blocked[:,j].all(2).any(1)).sum()),
                           independently_blocks_all=dict(zip(axes,veto.sum(0).tolist())))
    either=~blocked.all(1).any(1)
    return dict(free_fail=len(clear),no_alternative=int(stopped.sum()),feasible=int(clear.sum()),
                best_gap=min(gaps),median_gap=float(np.median(gaps)),by_head=per_head,
                independently_blocks_all=dict(zip(axes,either.sum(0).tolist())))


def run():
    manifest=OUT/"MANIFEST.json"
    summary=read(OUT/"summary.json")
    assert summary["scores"]==results()
    for key,code in [("bench","bench"),("bench_combined","bench_combined"),
                     ("latency","latency"),("panel","panel"),("panel_predictions","infer"),
                     ("panel_features","infer"),("diagnostics","audit"),("poses","poses"),
                     ("hard_cf","truth"),("summary","report")]:
        obj=read(OUT/(key+".json"))
        assert obj["source"]==sha(Path(__file__).with_name("roadmargin_"+code+".py")),key
        if key in ("summary","diagnostics"):
            for k,h in obj["refs"].items():
                assert sha(OUT/k)==h,k
    for key in ("poses","eval_poses","panel","panel_predictions","hard_cf"):
        ext=".csv" if key=="hard_cf" else ".npz"
        assert sha(OUT/(key+ext))==read(OUT/(key+".json"))["data"]
    time=read(OUT/"latency.json")
    assert time["issued"]==sha(OUT/"signatures.json")
    assert all(v["max_sdf_error_m"]==0 for v in time["arms"].values())
    ids=[[r["token"] for r in runs] for runs in time["trials"].values()]
    assert all(x==ids[0] and len(set(x))==48 for x in ids)
    stats=attrition()
    paths=sorted([*OUT.glob("*.json"),*OUT.glob("*.csv"),*OUT.glob("*.md"),*OUT.glob("*.npz"),
                  *(OUT/"panel").glob("*.json"),*(OUT/"panel").glob("*.csv")])
    hashes={p.relative_to(OUT).as_posix():sha(p) for p in paths if p!=manifest}
    info=dict(source=sha(Path(__file__)),hashes=hashes,posthoc_risks=stats)
    if manifest.exists():
        assert read(manifest)==info
    else:
        save(manifest,info)
    print("Verified",len(hashes),"artifacts and all paired actions.",json.dumps(stats))


if __name__=="__main__":
    run()
