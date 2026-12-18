"""Compare same-threshold and same-model native scores only after both panels are sealed."""
import csv
import io
import math
import os
from pathlib import Path

from mem70_threshold import ARMS, OUT, PRIMARY, VERSIONS, read, sha, save


def main():
    files = [OUT/"signatures.json", *(Path(__file__).parent.glob("mem70_threshold*.py"))]
    signed = read(OUT/"signatures.json")
    assert all(sha(OUT/k) == h for k, h in signed.items())
    results, rows, gate = [], {}, {}
    for suffix in ("", "panel"):
        folder = OUT/suffix
        issued = read(folder/"issued.json")
        report = read(folder/"results.json")
        assert report["threshold_source"] == sha(Path(__file__).with_name("mem70_threshold_score.py"))
        assert report["issued"] == sha(folder/"issued.json") and report["groups_csv"] == sha(folder/"groups.csv")
        assert all(sha(folder/name) == h for name, h in issued["refs"].items())
        assert report["mem70_arms"] == list(ARMS) and report["primary"] == PRIMARY
        assert rows.keys().isdisjoint(issued["rows"])
        files.extend(folder/k for k in ("issued.json", "results.json", "groups.csv"))
        for key in ARMS:
            record = issued["gate"][key]
            assert gate.setdefault(key, record)["threshold"] == record["threshold"]
        for arm in ("cf", *ARMS):
            for label in (("all",) if suffix else ("all", "regular", "shard")):
                actions = {t:r["choices"][arm]["action"] for t, r in issued["rows"].items()
                           if r["panel"] == ("hard" if label == "all" else label) and r["choices"][arm]["action"]}
                assert report["results"][label][arm]["actions"] == actions
        # Both own-cut C8 controls must reproduce the sealed experiment metrics.
        for version, level in (("V1", "high"), ("V2", "low")):
            original = VERSIONS[version]/suffix/"results.json"
            previous = read(original)
            assert previous["issued"] == sha(original.with_name("issued.json"))
            files.append(original)
            for label, table in previous["results"].items():
                control = table["C8_memory"]
                current = report["results"][label][version+"_C8_"+level]
                for k in ("actions", "details", "hard_pass", "score", "components", "lost"):
                    assert current.get(k) == control.get(k), (version, label, k)
        rows.update(issued["rows"])
        results.append(report)
    assert len(rows) == 1002
    first, second = results
    groups = {arm: first["results"]["all"][arm]["details"]+second["results"]["all"][arm]["details"]
              for arm in ("cf", *ARMS)}
    assert all(len(vals) == 34 for vals in groups.values())

    def difference(new, ref):
        changed = [r for r in rows.values() if r["choices"][new]["action"] != r["choices"][ref]["action"]]
        ds = [x-y for x, y in zip(groups[new], groups[ref], strict=True)]
        return dict(delta=math.fsum(ds)/34, wins=sum(v > 1.e-8 for v in ds),
                    losses=sum(v < -1.e-8 for v in ds), best_group=max(ds),
                    without_best=(math.fsum(ds)-max(ds))/33,
                    hard_changed=sum(r["panel"] == "hard" for r in changed),
                    parent_changed=sum(r["panel"] == "hard" and r["stage"] == 0 for r in changed),
                    regular_changed=sum(r["panel"] == "regular" for r in changed),
                    shard_changed=sum(r["panel"] == "shard" for r in changed))

    scores, hard_losses = {}, {}
    for arm in ("cf", *ARMS):
        records = [r["results"]["all"][arm] for r in results]
        fields = dict(threshold=gate[arm]["threshold"] if arm != "cf" else None,
                      own_calibration=gate[arm]["independently_calibrated"] if arm != "cf" else None,
                      hard=math.fsum(groups[arm])/34, first22=records[0]["score"], next12=records[1]["score"],
                      full=sum(r["hard_pass"] for r in records),
                      endpoint_retries=sum(len(r["endpoint_repairs"]) for r in records),
                      regular=first["results"]["regular"][arm]["score"],
                      shard=first["results"]["shard"][arm]["score"], **difference(arm, "cf"))
        current = fields.copy()
        if arm != "cf":
            p, q = [r["comparisons"][arm]["cf"] for r in results]
            bad = {m:p["lost_by_metric"][m]+q["lost_by_metric"][m] for m in p["lost_by_metric"]}
            hard_losses[arm] = dict(hard=bad, regular=p["lost_by_panel"]["regular"],
                                    shard=p["lost_by_panel"]["shard"])
            current.update(hard_loss=len(p["lost"]["all"])+len(q["lost"]["all"]),
                           ordinary_loss=len(p["lost"]["regular"])+len(p["lost"]["shard"]))
            assert current["hard_loss"] == len({t for tokens in bad.values() for t in tokens})
        else:
            current.update(hard_loss=0, ordinary_loss=0)
        current["nonregression"] = (not (current["hard_loss"] or current["ordinary_loss"]) and
                                    all(current[p] >= scores.get("cf", current)[p]-1.e-10 for p in ("regular","shard")))
        scores[arm] = current
        print(arm, {k:current[k] for k in ("hard", "regular", "shard", "full", "hard_loss", "ordinary_loss",
                                         "hard_changed", "parent_changed", "without_best")}, flush=True)
    contrasts = {}
    for view in ("B8", "C8"):
        same_model = {v:difference(f"{v}_{view}_low", f"{v}_{view}_high") for v in VERSIONS}
        same_cut = {level:difference(f"V2_{view}_{level}", f"V1_{view}_{level}") for level in ("high", "low")}
        total = difference(f"V2_{view}_low", f"V1_{view}_high")["delta"]
        threshold = (same_model["V1"]["delta"]+same_model["V2"]["delta"])/2
        version = (same_cut["high"]["delta"]+same_cut["low"]["delta"])/2
        assert abs(total-threshold-version) < 1.e-10
        contrasts[view] = dict(low_minus_high=same_model, v2_minus_v1=same_cut,
                               diagonal=total, mean_threshold=threshold, mean_version=version,
                               interaction=same_cut["low"]["delta"]-same_cut["high"]["delta"])
        print(view, "diagonal", total, "threshold", threshold, "version", version, flush=True)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=["arm", *scores["cf"]], lineterminator="\n")
    writer.writeheader()
    for key, data in scores.items():
        writer.writerow(dict(arm=key, **data))
    dest = OUT/"scores.csv"
    if dest.exists():
        assert dest.read_bytes() == stream.getvalue().encode()
    else:
        with dest.open("xb") as f:
            f.write(stream.getvalue().encode())
    files.append(dest)
    save(OUT/"summary.json", dict(scores=scores, contrasts=contrasts, groups=groups, losses=hard_losses,
        source=sha(Path(__file__)), checks=1002*len(ARMS),
        scope="Post-hoc sensitivity only. Only V1_C8_high and V2_C8_low are at their own calibrated cuts. "
              "All other arms borrow a C8 cut. Version contrasts include association, learned readouts and "
              "calibrated risk changes. They do not identify a pure causal effect of association.",
        pairing="34 equal-weight groups (22 main then 12 extra). Differences are paired. Mean threshold "
                "and version contributions average the two paths across the 2x2 grid.",
        refs={Path(os.path.relpath(f, OUT)).as_posix():sha(f) for f in files}))


if __name__ == "__main__":
    main()
