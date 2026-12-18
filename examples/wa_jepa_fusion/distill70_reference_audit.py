"""Independent arithmetic checks of the archived 22 complete groups.

Differences below are a symmetric decomposition of already scored records.
They are not predictions from an agent, and are never fed back into selection.
"""
import csv
from collections import Counter
import math
from pathlib import Path
from statistics import mean
from distill70_reference import DEST,read,save,sha
from navhard_score import split


def load(arm):
    with (DEST/(arm+".csv")).open(encoding="utf-8-sig",newline="") as stream:
        data={r["token"]:{k:float(v) for k,v in r.items() if k!="token"} for r in csv.DictReader(stream)}
    assert len(data)==550
    for r in data.values():
        hard=math.prod(r[k] for k in ("no_at_fault_collisions","drivable_area_compliance",
                                       "driving_direction_compliance","traffic_light_compliance"))
        soft=(5*(r["ego_progress"]+r["time_to_collision_within_bound"])+
              2*(r["lane_keeping"]+r["history_comfort"]+r["two_frame_extended_comfort"]))/16.
        assert abs(hard*soft-r["score"])<1.e-8 and r["weight"]>=0.
    return data


def main():
    scores=read(DEST/"results.json")
    assert all(sha(DEST/file)==k for file,k in scores["sources"].items())
    original=load("A")
    release=load("FPD")
    assert original.keys()==release.keys()==read(DEST/"issued.json")["rows"].keys()
    mapping=split()[1]
    with (DEST/"groups.csv").open(encoding="utf-8-sig",newline="") as stream:
        roster=list(csv.DictReader(stream))
    flagged=set(scores["endpoint_repairs"])
    details=[]
    seen=set()
    for g in roster:
        pair=(g["left"],g["right"])
        branches=mapping[pair]
        keys=[*pair,*(t for p in branches for t in p)]
        assert len(keys)==int(g["windows"]) and seen.isdisjoint(keys)
        seen.update(keys)
        score=Counter()
        gains=Counter()
        for p,kids in zip(pair,zip(*branches,strict=True),strict=True):
            parents=[]
            continuations=[]
            for name,d in (("A",original),("FPD",release)):
                parent=d[p]["score"]
                tail=math.fsum(d[t]["weight"]*d[t]["score"] for t in kids)
                assert abs(math.fsum(d[t]["weight"] for t in kids)-1.)<1.e-8
                score[name]+=50*parent*tail
                parents.append(parent)
                continuations.append(tail)
            gains["parent_score"]+=50*(parents[1]-parents[0])*mean(continuations)
            for t in kids:
                a,b=original[t],release[t]
                gains["parent_reweighting"]+=25*mean(parents)*(b["weight"]-a["weight"])*(b["score"]+a["score"])
                value=25*mean(parents)*(b["score"]-a["score"])*(b["weight"]+a["weight"])
                reason=("zero_to_positive" if a["score"]==0<b["score"] else
                        "positive_to_zero" if b["score"]==0<a["score"] else "other")
                gains["tail_"+reason]+=value
                gains["tail_scores"]+=value
        for name in ("A","FPD"):
            assert abs(score[name]-float(g[name]))<1.e-8
        assert abs(gains["tail_scores"]-sum(gains[k] for k in ("tail_zero_to_positive","tail_positive_to_zero","tail_other")))<1.e-8
        delta=score["FPD"]-score["A"]
        assert abs(delta-gains["parent_score"]-gains["parent_reweighting"]-gains["tail_scores"])<1.e-8
        details.append(dict(pair=pair,delta=delta,terms=gains,endpoint_adjusted=bool(set(keys)&flagged)))
    assert len(details)==22 and seen==original.keys()
    all_terms=set().union(*(r["terms"] for r in details))
    summary={k:mean(r["terms"][k] for r in details) for k in sorted(all_terms)}
    delta=mean(r["delta"] for r in details)
    assert abs(delta-scores["results"]["all"]["FPD_minus_A"]["delta"])<1.e-8
    save(DEST/"audit.json",dict(groups=details,delta=delta,terms=summary,source=sha(Path(__file__)),
        scored=sha(DEST/"results.json"),without_fpd_endpoint_adjustments=mean(r["delta"] for r in details if not r["endpoint_adjusted"])))
    print("delta",delta,summary)


if __name__=="__main__":
    main()
