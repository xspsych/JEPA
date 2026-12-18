"""Score a sealed V3 issue. All prior trajectories and evaluation caches are read-only."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import pickle
from unittest.mock import patch

import peer_rank_score as panel
import recover70_sim as recovery
import target70_sensor_score as regular
from peer_rank_paths import A, HARD, LAB, ROOT, checksum, read, sha
from target70_replicate_bank import rosters
from target70_sim import DEST as V1, PRIOR, initialize, ns

V2 = LAB / "recover70-v2"
DEST = LAB / "value70-v3"
ISSUED = DEST / "issued.json"
TOL = 1.e-8


def validate(issue, frozen):
    """Only metadata and the trajectory bank are inherited. Choices come from V3."""
    arms, rows = issue["arms"], issue["rows"]
    if not arms or "A" in arms or len(set(arms)) != len(arms):
        raise ValueError("Expected distinct non-baseline policy names")
    if rows.keys() != frozen.keys() or len(rows) != 708:
        raise ValueError("Incomplete or unexpected evaluation roster")
    for token, row in rows.items():
        if any(row[key] != frozen[token][key] for key in ("panel", "fold", "stage", "source", "paths")):
            raise ValueError(f"Changed input for {token}")
        if set(row["choices"]) != set(arms) or len(row["paths"]) != 25:
            raise ValueError(f"Unexpected policy or action bank for {token}")
        for name, pick in row["choices"].items():
            action = pick["action"]
            if type(action) is not int or not 0 <= action < 25:
                raise ValueError(f"Invalid action for {token} in {name}")


def load_issue():
    digest = sha(ISSUED)
    issue = read(ISSUED)
    for name, expected in issue["refs"].items():
        path = (DEST / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f"Unverified input {name}")
    archive = V2 / "extra-issued.json"
    signature = sha(archive)
    if signature != read(V2 / "MANIFEST.json")[archive.relative_to(ROOT).as_posix()]:
        raise ValueError("Frozen bank hash mismatch")
    validate(issue, read(archive)["rows"])
    return issue["rows"], issue["arms"], digest, signature


def groups_and_paths(rows):
    stages, official = ns.split()
    predictions = ns.read_predictions(A, stages)
    parts = dict(rosters())
    seen = set()
    for label, groups in parts.items():
        for roots, pairs in groups.items():
            assert official[roots] == pairs
            for pair in (roots, *pairs):
                for t in pair:
                    r = rows[t]
                    assert r["panel"] == "hard" and r["fold"] == label and t not in seen
                    assert (r["stage"], r["paths"][0], r["source"]) == tuple(predictions[t])
                    seen.add(t)
    assert len(seen) == 550 and seen == {t for t, r in rows.items() if r["panel"] == "hard"}
    parts["extra"] = {**parts["additional"], **parts["confirm-roster"]}
    parts["all"] = {**parts["pilot"], **parts["extra"]}
    assert [len(parts[x]) for x in ("pilot", "additional", "confirm-roster", "extra", "all")] == [8, 8, 6, 14, 22]
    paths = {t: HARD / file for stage in (1, 2)
             for t, file in read(HARD / f"stage{stage}-cache.json")["paths"].items()}
    return parts, paths


def hard_row(t, k, stage, digest, cache, stats):
    name = t + ".pkl"
    files = [A / "reactive-score-rows" / name] if k == 0 else [
        root / "native" / str(k) / "rows" / name for root in (DEST, V2, V1)]
    if stage == 1 and 1 <= k <= 3:
        files.extend(PRIOR / field / str(k) / "rows" / name for field in ("hard", "additional"))
    for file in files:
        if not file.is_file():
            continue
        saved = pickle.loads(file.read_bytes())
        if saved["prediction_sha256"] != digest or tuple(saved["cache_signature"]) != ns.signature(cache):
            continue
        df = saved["row"]
        assert list(df.token) == [t] and df.iloc[0].valid and int(df.iloc[0].frame_type) == stage
        stats[file.relative_to(LAB).parts[0]] += 1
        return df
    if k == 0:
        raise ValueError(f"Missing or stale baseline {t}")
    return None


def score_batch(task):
    # Spawned workers import V2 globals afresh on Windows. Redirect writes inside each worker.
    with patch.object(recovery, "DEST", DEST):
        return recovery.worker(task)


def hard_data(rows, paths, stats):
    work = defaultdict(list)
    data = {}
    for t, r in rows.items():
        if r["panel"] != "hard":
            continue
        opts = data[t] = [None] * 25
        stage = r["stage"]
        for k in {0} | {p["action"] for p in r["choices"].values()}:
            traj = r["paths"][k]
            digest = checksum(traj) if k else r["source"]
            opts[k] = hard_row(t, k, stage, digest, paths[t], stats)
            if opts[k] is None:
                work[k, stage].append((t, (stage, traj, digest), paths[t]))
    if work:
        tasks = [(k, batch[i:i+3]) for (k, _), batch in work.items() for i in range(0, len(batch), 3)]
        with ProcessPoolExecutor(max_workers=2, initializer=initialize) as pool:
            stats["new_hard"] = sum(pool.map(score_batch, tasks))
        for (k, stage), entries in work.items():
            for t, (_, _, digest), cache in entries:
                data[t][k] = hard_row(t, k, stage, digest, cache, stats)
                assert data[t][k] is not None
    return data


def regular_data(rows, label):
    """Reuse verified old replay rows. The existing single-stage scorer handles misses."""
    stored = {}
    pending = {}
    base = PRIOR / ("normal-rows" if label == "regular" else "shard-rows")
    for t, r in rows.items():
        if r["panel"] != label:
            continue
        name = t + ".pkl"
        missing = {}
        for k in {p["action"] for p in r["choices"].values()} - {0}:
            if k <= 3:
                pack = pickle.loads((base / name).read_bytes())
                assert pack.get("sha", pack.get("paths")) == checksum(r["paths"][:4])
                if pack["rows"][k] is not None:
                    stored[t, k] = pack["rows"][k]
                    continue
            for root in (V2, V1):
                path = root / "regular" / str(k) / name
                if path.is_file():
                    pack = pickle.loads(path.read_bytes())
                    if pack["sha"] == checksum(r["paths"][k]):
                        stored[t, k] = pack["row"]
                        break
            else:
                missing[k] = {"action": k}
        pending[t] = dict(r, choices=missing)
    with patch.object(regular, "DEST", DEST):
        data = regular.regular(pending, label)
    for (t, k), df in stored.items():
        data[t][k] = df
    assert data.keys() == pending.keys() and len(data) == 79
    for t, opts in data.items():
        for k in {0} | {v["action"] for v in rows[t]["choices"].values()}:
            assert list(opts[k].token) == [t] and opts[k].iloc[0].valid
    return data


def perturbations(groups, data, base, current, policy):
    """Only simulation outputs are used. Distances are relative to A in metres."""
    np = ns.nav.np
    result = {}
    for roots, pairs in groups.items():
        for parent, children in zip(roots, zip(*pairs, strict=True), strict=True):
            if not policy[parent]:
                continue
            # The native aggregator drops ego_simulated_states before returning scores.
            x, y = (data[parent][k].iloc[0] for k in (0, policy[parent]))
            displacement = np.linalg.norm(y.ego_simulated_states[:, :2] - x.ego_simulated_states[:, :2], axis=1)
            before, after = [df.loc[list(children), "weight"].to_numpy(float) for df in (base, current)]
            result[parent] = dict(
                requested_m=math.hypot(y.endpoint_x - x.endpoint_x, y.endpoint_y - x.endpoint_y),
                tracked_m=float(displacement[-1]), max_tracked_m=float(displacement.max()),
                branch_tv=float(.5 * np.abs(before / before.sum() - after / after.sum()).sum()),
                top_branch_changed=bool(before.argmax() != after.argmax()))
    return result


def measure(label, data, rows, arms, groups=None):
    evaluate = panel.evaluate_hard if groups else regular.evaluate_regular
    reference = evaluate(data, {})
    baseline = reference[1]
    results, memo = {}, {}
    for arm in ["A", *arms]:
        policy = {t: 0 if arm == "A" else rows[t]["choices"][arm]["action"] for t in data}
        key = tuple(policy.values())
        if key not in memo:
            evaluated = evaluate(data, policy) if any(key) else reference
            out = panel.measure(data, policy, baseline, lambda *_: evaluated)
            out["lost"] = sorted({t for v in out["violations"].values() for t in v["lost"]})
            out["actions"] = {t: policy[t] for t in out["changed"]}
            out["parents_changed"] = sum(rows[t]["stage"] == 0 for t in out["changed"])
            out["recovery_actions"] = sum(k >= 20 for k in key)
            out["delta"] = out["score"] - reference[0]
            if groups:
                out["parent_perturbations"] = perturbations(groups, data, baseline, evaluated[1], policy)
                assert len(out["parent_perturbations"]) == out["parents_changed"]
                # Reweight every branch at the vehicle's tracked endpoint, including unchanged A.
                tracked = {t: [options[policy[t]]] for t, options in data.items()}
                for roots in groups:
                    for t in roots:
                        df = tracked[t][0]
                        x, y = df.iloc[0].ego_simulated_states[-1, :2]
                        tracked[t] = [df.assign(endpoint_x=x, endpoint_y=y)]
                out["tracked_score"], _, out["tracked_details"] = evaluate(tracked, {})
            memo[key] = out
        results[arm] = m = memo[key]
        print(label, arm, round(m["score"], 7), "changed", len(m["changed"]), "parents",
              m["parents_changed"], "pass", m["hard_pass"], "lost", len(m["lost"]), flush=True)
    return results


def reconcile(results, arms):
    prior = read(V2 / "replication.json")["results"]
    for label, models in results.items():
        assert abs(models["A"]["score"] - prior[label]["A"]["score"]) < TOL
        assert models["A"]["hard_pass"] == prior[label]["A"]["hard_pass"]
    for arm in ["A", *arms]:
        for merged, a, b in (("extra", "additional", "confirm-roster"), ("all", "pilot", "extra")):
            whole, left, right = (results[k][arm] for k in (merged, a, b))
            for field in ("details", "tracked_details"):
                assert all(abs(x - y) < TOL for x, y in zip(whole[field], left[field] + right[field], strict=True))
            for field in ("hard_pass", "parents_changed"):
                assert whole[field] == left[field] + right[field]
            assert set(whole["lost"]) == set(left["lost"]) | set(right["lost"])


def main():
    rows, arms, digest, archive = load_issue()
    parts, paths = groups_and_paths(rows)
    initialize()
    panel.nav, panel.official, panel.sample = ns.nav, ns.official, ns.simulator.proposal_sampling
    stats, results = Counter(), {}
    hard = hard_data(rows, paths, stats)
    print("Hard row sources", dict(stats), flush=True)
    for label, groups in parts.items():
        subset = {t: hard[t] for roots, pairs in groups.items() for pair in (roots, *pairs) for t in pair}
        with patch.object(panel, "groups", return_value=groups):
            results[label] = measure(label, subset, rows, arms, groups)
    for label in ("regular", "shard"):
        results[label] = measure(label, regular_data(rows, label), rows, arms)
    reconcile(results, arms)
    if sha(ISSUED) != digest:
        raise ValueError("Policy issue changed during evaluation")
    ns.write_json(DEST / "results.json", dict(results=results, source=sha(Path(__file__)),
                  issued=digest, bank=archive, hard_cache=dict(stats)))


if __name__ == "__main__":
    main()
