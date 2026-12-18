"""Post-score audit only. Compare the frozen decisions, never refit on these windows."""
from pathlib import Path
import csv
import numpy as np
from failure70_train import OUT, read, write, sha, checked
from query70_audit import ARCHIVE


def net_values(row, z, i):
    paths = np.asarray(row["paths"])
    dist = np.linalg.norm(paths[..., :2] - paths[:1, :, :2], axis=-1)
    cost = .004*dist[:, -1] + .006*dist.mean(1)
    q = z["cf_now"][i]
    tail = z["cf_future_metrics"][i, :, :, 0].astype(float)
    best = tail.max(1)
    u = q*best
    return q, tail, cost, q-q[0]-cost, u-u[0]-cost


def measured(rows, z, ids, cut):
    targets = read(ARCHIVE)["decisions"]["rows"]
    grid = read(OUT/"../recover70-v2/grids.json")
    assert len(targets) == 40 and set(targets) <= set(grid["ids"])
    details = {}
    for t in targets:
        row, j = rows[t], ids[t]
        assert row["choices"]["baseline"]["action"] == targets[t]["chosen"]
        known = np.asarray(grid["ids"][t])
        hard = np.asarray(grid["hard"][t])
        assert known[0] == 0 and hard[0].min() < 1.-1.e-10
        good = known[hard.min(1) >= 1.-1.e-10]
        ok = good[z["risk"][j, good].max(1) <= .05]
        _, _, _, now, joint = net_values(row, z, j)
        chosen = row["choices"]["cf"]["action"]
        free = row["choices"]["history"]["action"] == 0
        details[t] = dict(free=free, measured=good.tolist(), safe=ok.tolist(),
                          now_positive=ok[now[ok] > 0].tolist(), positive=ok[joint[ok] > 0].tolist(),
                          passed=ok[joint[ok] > cut].tolist(), selected=chosen,
                          known_repair=bool(chosen in good), unmeasured=bool(chosen not in known))
    keys = ["measured", "safe", "now_positive", "positive", "passed", "known_repair", "unmeasured"]
    def counts(free):
        selected = [v for v in details.values() if not free or v["free"]]
        return dict(n=len(selected), **{k:sum(bool(r[k]) for r in selected) for k in keys})
    return dict(all=counts(False), free=counts(True), details=details)


def held_out(cut,refs):
    """Measure attrition for the four held-out failures. No threshold search."""
    probe=read(OUT/"probe.json")
    stats=probe["stats"]
    z=checked(OUT/"test.npz")
    old=checked(OUT/"../advantage70-v1/test.npz")
    np.testing.assert_array_equal(z["token"],old["token"])
    labels=read(OUT/"../value70-v3/labels.json")
    bank=read(OUT/"branch/sealed.json")
    records={}
    for case in stats["arms"]["cf"]["candidate_choices"]:
        t=case["token"]
        j=list(z["token"]).index(t)
        initial="../value70-v3/training/"+t+".npz"
        future="branch/"+t+".npz"
        for path,info in ((initial,labels),(future,bank)):
            refs[path]=sha(OUT/path)
            assert refs[path]==info["files"][t]
        d=checked(OUT/initial)
        b=checked(OUT/future)
        start=d["metrics"][:,:4].min(1)>=1.-1.e-10
        end=b["tail"][...,:4].min(2)>=1.-1.e-10
        assert not start[0]
        valid=start & end.any(1)
        wa=old["wa_risk"][j]
        student=old["joint_risk"][j]
        risk=np.maximum(wa,student)
        both=valid & (risk.max(1)<=.05)
        _,f,_,_,net=net_values(d,z,j)
        continued=end[np.arange(len(start)),f.argmax(1)]
        best=int(case["best"])
        records[t]=dict(failed_indices=np.where(d["metrics"][0,:4]<1.-1.e-10)[0].tolist(),
            two_stages=int(valid.sum()),wa=int((valid & (wa.max(1)<=.05)).sum()),
            student=int((valid & (student.max(1)<=.05)).sum()),both=int(both.sum()),
            after_cut=int((both & (net>cut)).sum()),best=best,picked=case["picked"],
            best_repaired=bool(start[best] and continued[best]),
            best_net_after_risk=float(net[both].max()) if both.any() else None,
            safe_and_continued=int((both & continued).sum()),
            wa_min_by_component=wa[valid].min(0).tolist(),
            student_min_by_component=student[valid].min(0).tolist(),
            min_required_risk_by_component=risk[valid].min(0).tolist())
    counts={k:sum(bool(v[k]) for v in records.values()) for k in
            ("two_stages","wa","student","both","after_cut","best_repaired","safe_and_continued","picked")}
    assert len(records)==stats["failed"] and counts["both"]==stats["risk_survivors"]
    print("held out",counts,flush=True)
    return dict(metrics=labels["metrics"][:4],counts=counts,details=records)


def main():
    sources = ["summary.json", "locked.json", "issued.json", "results.json", "groups.csv",
               "panel/results.json", "panel/groups.csv", "predicted.npz", "../recover70-v2/grids.json",
               "test.npz","probe.json","../advantage70-v1/test.npz","../value70-v3/labels.json","branch/sealed.json",
               "../../../refine-logs/wa-jepa-qinmeng/navhard-recovery/fpd-gap-audit/matched22.json"]
    assert (OUT/sources[-1]).resolve() == ARCHIVE.resolve()
    refs = {k:sha(OUT/k) for k in sources}
    s = read(OUT/"summary.json")
    assert all(sha(OUT/k)==v for k,v in s["refs"].items())
    rows = read(OUT/"issued.json")["rows"]
    cuts = read(OUT/"locked.json")["cuts"]
    z = checked(OUT/"predicted.npz")
    ids = {t:j for j,t in enumerate(z["token"])}
    panels = [read(OUT/f)["results"]["all"] for f in ("results.json","panel/results.json")]
    a = panels[0]
    audit = {}
    for entry in s["edits"]["cf"]:
        t, k = entry["token"], entry["action"]
        row, j = rows[t], ids[t]
        assert row["choices"]["history"]["action"] == 0 and k > 0
        q, f, cost, immediate, gain = net_values(row, z, j)
        v = row["choices"]
        r = z["risk"][j].max(1)
        feasible = r <= .05
        feasible[0] = True
        assert k == np.where(feasible, gain, -np.inf).argmax() and gain[k] > cuts["cf"]
        def snapshot(ix):
            return dict(action=int(ix), q=float(q[ix]), second=int(f[ix].argmax()),
                        future=float(f[ix].max()), risk_max=float(r[ix]), cost=float(cost[ix]),
                        net_now=float(immediate[ix]), net_cf=float(gain[ix]))
        delta = a["cf"]["window_deltas"].get(t, 0)-a["history"]["window_deltas"].get(t, 0)
        better = [m for m,x in a["cf"]["violations"].items()
                  if t in x["gained"] and t not in a["history"]["violations"][m]["gained"]]
        audit[t] = dict(fold=row["fold"], stage=row["stage"], base=snapshot(0), chosen=snapshot(k),
                        controls={m:c["action"] for m,c in v.items() if not m.endswith("_plus")},
                        window_delta=delta, gained=better, parent=a["cf"]["parent_perturbations"].get(t))
        print(t, k, "q, q0, tail, tail0, net_now, net_cf, window", *(round(float(x),5) for x in
              (q[k], q[0], f[k].max(), f[0].max(), immediate[k], gain[k], delta)), better)
    group_changes = []
    for name,panel in zip(("","panel/"),panels):
        with (OUT/(name+"groups.csv")).open(encoding="utf-8-sig") as fp:
            for j,g in enumerate(csv.DictReader(fp)):
                diff = float(g["cf"])-float(g["history"])
                if abs(diff)>1.e-8:
                    group_changes.append(dict(panel=name or "main",fold=g["fold"], group=g["group"],
                        left=g["left"], right=g["right"], delta=diff,
                        scores={k:float(g[k]) for k in ("history","cf","now","now_fixed","shared","shared_fixed")},
                        tracked_delta=panel["cf"]["tracked_details"][j]-panel["history"]["tracked_details"][j]))
    assert abs(sum(v["delta"] for v in group_changes)/34-s["scores"]["cf"]["delta"])<1.e-8
    tracked = {k:float(np.mean([v for panel in panels for v in panel[k]["tracked_details"]]))
               for k in ("history","cf","now_fixed")}
    failures = measured(rows, z, ids, cuts["cf"])
    print(failures["all"], failures["free"])
    new = set(a["cf"]["rescues"])-set(a["history"]["rescues"])
    failures["rescued_in_replay"]=sorted(new & set(failures["details"]))
    held=held_out(cuts["cf"],refs)
    write(OUT/"trace.json", dict(source=sha(Path(__file__)), refs=refs, cuts=cuts, edits=audit,
          group_changes=group_changes, tracked=tracked, previous_failures=failures, held_out=held))


if __name__ == "__main__":
    main()
