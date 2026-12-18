"""Post-score audit of identical cf paths. No decisions or fitting occur in this module."""
from pathlib import Path
import csv
from roadmargin_issue import (BASE, OUT, VIEWS, BANDS, read, sha, save, align, poses, verified,
                              np, fw, ev, evidence)


def results():
    folders=(OUT,OUT/"panel")
    signed=read(OUT/"signatures.json")
    scores={}
    paired=[]
    for f in folders:
        info=read(f/"results.json")
        assert info["issued"]==sha(f/"issued.json")==signed[(f/"issued.json").relative_to(OUT).as_posix()]
        assert info["groups_csv"]==sha(f/"groups.csv")
        assert info["roadmargin_source"]==sha(Path(__file__).with_name("roadmargin_score.py"))
        paired.append(info)
    arms=["cf",*paired[0]["roadmargin_arms"]]
    for k in arms:
        a,b=[r["results"]["all"][k] for r in paired]
        if k!="cf":
            for report in paired:
                audit=report["comparisons"][k]["cf"]
                assert audit["hard_ok"] and audit["delta"]==0 and not any(audit["lost"].values())
        assert len(a["details"])==22 and len(b["details"])==12
        scores[k]=dict(first22=a["score"],added12=b["score"],hard=float(np.mean(a["details"]+b["details"])),
                       hard_pass=a["hard_pass"]+b["hard_pass"],
                       **{panel:paired[0]["results"][panel][k]["score"] for panel in ("regular","shard")})
    return scores


def opportunities(arms):
    cutoff=read(BASE/"locked.json")["cuts"]["cf"]
    rows={}
    for suffix in ("","panel"):
        d=read(OUT/suffix/"issued.json")
        other=read(BASE/suffix/"issued.json")
        fallback=set(d["visual_coverage"]["fallback"])
        with np.load(BASE/suffix/"predicted.npz") as pred:
            np.testing.assert_array_equal(pred["token"],list(d["rows"]))
            p=fw.propose(np.asarray([r["paths"] for r in d["rows"].values()]),pred["cf_joint"],pred["risk"])
        gains=np.where(p.eligible,p.utility,-np.inf)
        gains[:,0]+=cutoff
        ranked=np.sort(gains,axis=1)
        for j,(t,r) in enumerate(d["rows"].items()):
            assert t not in rows
            k=r["choices"]["cf"]["action"]
            # Exact action and geometry equality is a finding specific to this sealed run.
            assert k==other["rows"][t]["choices"]["cf"]["action"] and r["paths"]==other["rows"][t]["paths"]
            assert all(r["choices"][arm]["action"]==k for arm in arms)
            known=t not in fallback
            free=known and r["choices"]["history"]["action"]==0
            feasible=free and bool(p.eligible[j,1:].any())
            gap=ranked[j,-1]-ranked[j,-2]
            rows[t]=dict(panel=r["panel"],stage=r["stage"],action=k,known=known,free=free,feasible=feasible,
                         possible=feasible and bool(gap<=.05),gap=float(gap) if feasible else None)
    output={}
    for key in ("hard","ordinary"):
        group=[r for r in rows.values() if (r["panel"]=="hard")==(key=="hard")]
        output[key]=dict(total=len(group),**{k:sum(r[k] for r in group) for k in
                         ("known","free","feasible","possible")})
    return rows,output


def metrics(y,risk):
    valid=np.isfinite(risk)
    assert valid.all()
    z=risk[y,None]-risk[~y][None,:]
    stats=ev.alerts(y,risk,valid,0.)
    stats["auc"]=float((z>0).mean()+.5*(z==0).mean())
    # Test-label budgets are diagnostics only. No threshold is applied to any submitted action.
    stats["posthoc_at_most_fp"]={}
    for count in (6,34,69):
        if count<len(risk[~y]):
            cut=np.sort(risk[~y])[-1-count]
            v=ev.alerts(y,risk,valid,cut)
            stats["posthoc_at_most_fp"][str(count)]={"tp":v["tp"],"fp":v["fp"]}
    return stats


def run():
    scores=results()
    rows,counts=opportunities(scores)
    assert sha(OUT/"hard_cf.csv")==read(OUT/"hard_cf.json")["data"]
    with (OUT/"hard_cf.csv").open(encoding="utf-8") as f:
        labels={r["token"]:r for r in csv.DictReader(f)}
    tokens=list(labels)
    assert set(tokens)=={t for t,r in rows.items() if r["panel"]=="hard"} and len(tokens)==844
    for t in tokens:
        for k in ("action","stage"):
            assert rows[t][k]==int(labels[t][k])
    fail=np.array([float(labels[t]["drivable_area_compliance"])<1-1.e-10 for t in tokens])
    others=("no_at_fault_collisions","driving_direction_compliance","traffic_light_compliance")
    only=fail & np.array([all(float(labels[t][k])==1 for k in others) for t in tokens])
    stage=np.array([rows[t]["stage"] for t in tokens])
    possible=np.array([rows[t]["possible"] for t in tokens])
    opportunity={k:dict(road_failed=int((mask&fail).sum()),road_only=int((mask&only).sum()))
                 for k,mask in [(k,np.array([rows[t][k] for t in tokens])) for k in
                                     ("known","free","feasible","possible")]}
    for t in tokens:
        if rows[t]["possible"]:
            print("potential",t,rows[t]["gap"],labels[t]["drivable_area_compliance"])
    sample=poses("eval_poses",tokens)
    assert sample.inside.all()
    idx=(np.arange(len(tokens)),np.array([rows[t]["action"] for t in tokens]))
    with verified(OUT/"panel_predictions.npz") as z:
        ix=align(z["token"],tokens)
        fields={k:sample(z[k][ix]) for k in VIEWS}
    alerts={}
    for k in VIEWS:
        alerts[k+"_0"]=-fields[k][idx].min((1,2))
        if k=="A8":
            continue
        for band in BANDS:
            e=evidence(fields,k,band)
            alerts[k+"_"+band]=-e.clearance_after_buffer[idx]
    tests={}
    for k,risk in alerts.items():
        tests[k]=metrics(fail,risk)
        fire=risk>0.
        tests[k].update(road_only_tp=int((only&fire).sum()),possible_tp=int((possible&fire&fail).sum()))
        for s in (0,1):
            mask=stage==s
            tests[k]["stage"+str(s)]=ev.alerts(fail[mask],risk[mask],np.ones(mask.sum(),bool),0.)
    paired={}
    for tag in ("0",*BANDS):
        b,c=[alerts[k+"_"+tag]>0 for k in VIEWS[1:]]
        paired[tag]={k:dict(tp=int((fire&fail).sum()),fp=int((fire&~fail).sum()))
                     for k,fire in (("both",b&c),("only_B8",b&~c),("only_C8",~b&c))}
    report=dict(scores=scores,coverage=counts,opportunities=opportunity,
            diagnostics=tests,paired=paired,source=sha(Path(__file__)),
            refs={k:sha(OUT/k) for k in ("hard_cf.json","results.json","panel/results.json",
                                    "signatures.json","diagnostics.json","panel_predictions.json","eval_poses.json")})
    save(OUT/"summary.json",report)
    with (OUT/"windows.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["token","stage","cf_action","road_failure","only_road_failure","eligible_alternative",
                    "gap","possibly_changeable",*alerts])
        for i,t in enumerate(tokens):
            r=rows[t]
            w.writerow([t,stage[i],r["action"],int(fail[i]),int(only[i]),int(r["feasible"]),
                        r["gap"],int(possible[i]),*[s[i] for s in alerts.values()]])
    print(scores["cf"],counts,opportunity)
    print({k:(s["tp"],s["fp"],round(s["auc"],4)) for k,s in tests.items()})


if __name__=="__main__":
    run()
