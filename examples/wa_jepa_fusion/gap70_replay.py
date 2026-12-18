"""Read sealed FPD trajectories only. Replay the four independent 22-group policies."""
import argparse
import csv
import math
import pickle
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from unittest.mock import patch

from distill70_reference import DEST as REF, V5, roster, save
from peer_rank_paths import LAB, A, read, sha, checksum
from target70_sim import initialize, ns
import recover70_sim as recovery
import value70_score as native


OUT = LAB / "gap70-v1"
ARMS = ("full", "pool_score", "pool_gen", "pool_both")
TOL = 1.e-8


def run(task):
    with patch.object(recovery, "DEST", OUT):
        return recovery.worker(task)


def load_when_ready(file, follow):
    deadline = time.monotonic() + 600
    while follow and not file.is_file() and time.monotonic() < deadline:
        time.sleep(1.)
    return read(file)


def check_row(t, stage, row, version, original):
    if (row["token"], row["stage"], row["version"]) != (t, stage, version):
        raise ValueError(f"Wrong trajectory identity for {t}")
    if set(row["paths"]) != set(ARMS) or row["paths"]["full"] != original[t]["poses"]:
        raise ValueError(f"Reference mismatch at {t}")
    for poses in row["paths"].values():
        if len(poses) != 8 or not all(len(x) == 3 and all(map(math.isfinite, x)) for x in poses):
            raise ValueError(f"Invalid trajectory for {t}")


def cache_file(k, t):
    return (REF if k == 1 else OUT) / "native" / str(k) / "rows" / (t + ".pkl")


def score_rows(paths, stages, original, follow, workers):
    protocol = load_when_ready(OUT / "protocol.json", follow)
    signature = sha(OUT / "protocol.json")
    version = protocol["version"]
    assert protocol["roster"] == stages and version == checksum(protocol["identity"])
    rows = {}
    missing = dict(stages)
    queues = {(k, s): deque() for k in (2, 3, 4) for s in (0, 1)}
    active = {}
    new = reused = 0
    start = last = time.monotonic()
    scan = log = 0.
    order = (2, 3, 4)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        while missing or active or any(queues.values()):
            now = time.monotonic()
            if missing and now >= scan:
                for t in tuple(missing):
                    file = OUT / "trajectories" / (t + ".json")
                    if not file.is_file():
                        continue
                    row = read(file)
                    stage = missing.pop(t)
                    check_row(t, stage, row, version, original)
                    rows[t] = row
                    for k in (2, 3, 4):
                        if cache_file(k, t).is_file():
                            # All signatures, including reused rows, are verified before aggregation.
                            reused += 1
                            continue
                        p = row["paths"][ARMS[k-1]]
                        queues[k, stage].append((t, (stage, p, checksum(p)), paths[t]))
                    last = time.monotonic()
                if missing and (not follow or now-last > 600.):
                    raise RuntimeError(f"Missing {len(missing)} trajectories, first {next(iter(missing))}")
                scan = time.monotonic() + 1.
            while len(active) < workers * 2 and any(queues.values()):
                # Rotate the two single interventions, only using spare slots for both.
                k, stage = next((i, s) for i in order for s in (0, 1) if queues[i, s])
                q = queues[k, stage]
                batch = [q.popleft() for _ in range(min(3, len(q)))]
                active[pool.submit(run, (k, batch))] = len(batch)
                order = (3, 2, 4) if k == 2 else (2, 3, 4)
            if active:
                done, _ = wait(active, timeout=1., return_when=FIRST_COMPLETED)
                for future in done:
                    count = future.result()
                    assert count == active.pop(future)
                    new += count
            elif missing:
                time.sleep(.5)
            if time.monotonic() >= log:
                print("trajectories", len(rows), "scored", new, "cached", reused,
                      "seconds", round(time.monotonic()-start, 1), flush=True)
                log = time.monotonic() + 15.
    assert new + reused == len(stages) * 3
    issue = load_when_ready(OUT / "issued.json", follow)
    assert signature == sha(OUT / "protocol.json") == issue["protocol"]
    assert issue["rows"] == rows
    print("verified issue", len(rows), "scored", new, "cached", reused, flush=True)
    return rows


def read_native(rows, paths):
    initialize()
    panel = native.panel
    panel.nav, panel.official, panel.sample = ns.nav, ns.official, ns.simulator.proposal_sampling
    runtime = read(A / "reactive_epdms.json")["source_sha256"]
    for f in (ns.SPLITS / "navhard_two_stage.yaml", ns.CFG / "pdm_scoring/scorer/pdm_scorer.yaml",
              ns.CFG / "common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml", Path(ns.official.__file__)):
        assert sha(f) == runtime[f.name], f
    data = {}
    fixes = {k: [] for k in ARMS}
    for t, row in rows.items():
        data[t] = []
        for k, arm in enumerate(ARMS, 1):
            rec = pickle.loads(cache_file(k, t).read_bytes())
            assert rec["prediction_sha256"] == checksum(row["paths"][arm]), (t, arm)
            assert tuple(rec["cache_signature"]) == ns.signature(paths[t]), (t, arm)
            df = rec["row"]
            assert list(df.token) == [t] and df.iloc[0].valid and int(df.iloc[0].frame_type) == row["stage"]
            if rec.get("numeric_repair"):
                fixes[arm].append(t)
            data[t].append(df)
    return data, fixes


def summarize(data, groups, frozen, export):
    panel = native.panel
    out = {}
    columns = ["weight", "score", *panel.HARD_KEYS, *panel.SOFT]
    with patch.object(panel, "groups", return_value=groups):
        for index, arm in enumerate(ARMS):
            score, table, details = panel.evaluate_hard(data, dict.fromkeys(data, index))
            vals = ns.official.calculate_individual_mapping_scores(table.reset_index()[["token", *columns]], groups)
            assert abs(score - 100*vals[0]["score"]) < TOL
            hard = table[list(panel.HARD_KEYS)]
            if arm == "full":
                base = hard
                assert abs(score-frozen["score"]) < TOL
                assert all(abs(x-y)<TOL for x,y in zip(frozen["details"], details, strict=True))
                assert int((hard.min(axis=1)>=1.-1.e-10).sum()) == frozen["hard_pass"]
            bad = {c: list(hard.index[hard[c] < base.loc[hard.index, c]-1.e-10]) for c in hard}
            out[arm] = dict(score=score, details=details, hard_pass=int((hard.min(axis=1)>=1.-1.e-10).sum()),
                zero=int((hard.min(axis=1)==0).sum()), below_full={c:int((hard[c]<1.-1.e-10).sum()) for c in hard},
                lost_vs_full=bad, lost_windows=len(set().union(*bad.values())),
                components={name:{c:float(v[c])*100 for c in ("score", *panel.HARD_KEYS, *panel.SOFT)}
                            for name,v in zip(("combined", "original", "rendered"), vals, strict=True)})
            if export:
                table[columns].to_csv(OUT / (arm+".csv"))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--follow", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    stages = roster()
    ref = read(REF / "results.json")
    assert all(sha(REF/name) == h for name,h in ref["sources"].items())
    original = read(REF / "issued.json")["rows"]
    assert {t:r["stage"] for t,r in original.items()} == stages
    groups, paths = native.groups_and_paths(read(V5 / "issued.json")["rows"])
    rows = score_rows(paths, stages, original, args.follow, args.workers)
    signatures = {f:sha(OUT / f) for f in ("protocol.json", "issued.json", "../distill70-v6/reference/results.json")}
    data, fixes = read_native(rows, paths)
    results = {}
    for name, part in groups.items():
        block = {t:data[t] for roots,kids in part.items() for pair in (roots,*kids) for t in pair}
        results[name] = summarize(block, part, ref["results"][name]["FPD"], name == "all")
        print(name, len(block), {arm:round(x["score"], 5) for arm,x in results[name].items()}, flush=True)
    with (OUT/"groups.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "left", "right", "windows", *ARMS])
        for name in ("pilot", "additional", "confirm-roster"):
            for i, ((left,right), kids) in enumerate(groups[name].items()):
                writer.writerow([name, left, right, 2+2*len(kids), *(results[name][a]["details"][i] for a in ARMS)])
    assert all(sha(OUT/name) == h for name,h in signatures.items())
    signatures.update({f:sha(OUT/f) for f in ["groups.csv", *(a+".csv" for a in ARMS)]})
    save(OUT/"replay.json", dict(results=results, sources=signatures, endpoint_repairs=fixes,
         source=sha(Path(__file__)), count=len(rows), arms=ARMS))


if __name__ == "__main__":
    main()
