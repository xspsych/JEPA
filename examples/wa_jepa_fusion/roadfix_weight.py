"""Post-hoc Hard score bounds. No action indices or policy are produced."""
from collections import defaultdict
import csv
import hashlib
import inspect
import itertools
import json
import math
from pathlib import Path
import pickle
from unittest.mock import patch

import roadfix_native as diagnostic
from roadfix_native import (OUT, ROOT, LAB, MARGIN, QM, HARD, A, KEYS, initialize, ns,
                            sha, read, checksum, save)
import roadmargin_truth as truth
from target70_replicate_bank import rosters

EPS = 1.e-10


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify(root, refs):
    for name, digest in refs.items():
        assert sha(root/name) == digest, name


def baseline(paths, files):
    """Reconstruct original cf decisions, mapping and paired scores from sealed rows."""
    meta = read(MARGIN/"hard_cf.json")
    verify(ROOT, meta["refs"])
    assert meta["data"] == sha(MARGIN/"hard_cf.csv")
    assert meta["source"] == sha(Path(truth.__file__))
    frozen = {r["token"]: r for r in csv_rows(MARGIN/"hard_cf.csv")}
    qm = {r["token"]: r for r in csv_rows(truth.GAP/"qm.csv")}
    seal = read(QM/"MANIFEST.json")
    assert seal[(QM/"summary.json").relative_to(ROOT).as_posix()] == sha(QM/"summary.json")
    official = ns.split()[1]
    mappings = {roots: pairs for _, groups in rosters() for roots, pairs in groups.items()}
    assert len(mappings) == 22
    raw, rows, scores, detail = {}, {}, [], []
    lookup = truth.scoring.hard_row

    def capture(t, *args):
        value = lookup(t, *args)
        assert t not in raw and value is not None
        raw[t] = value
        return value

    for suffix in ("", "panel"):
        with patch.object(truth.scoring, "hard_row", capture):
            items, _ = truth.fetch(suffix, paths, qm, seal)
        for r in items:
            assert {k: str(v) for k, v in r.items()} == frozen[r["token"]]
        rows.update({t: r for t, r in read(QM/suffix/"issued.json")["rows"].items()
                     if r["panel"] == "hard"})
        result = read(QM/suffix/"results.json")
        if suffix:
            for item in result["selected"]:
                roots = tuple(item["roots"])
                mappings[roots] = official[roots]
        cf = result["results"]["all"]["cf"]
        scores.append(cf["score"])
        detail.extend(cf["details"])
    assert len(mappings) == 34 and all(official[k] == v for k, v in mappings.items())
    flat = [t for roots, pairs in mappings.items() for p in (roots, *pairs) for t in p]
    assert len(flat) == len(raw) == len(rows) == len(frozen) == len(set(flat)) == 844
    assert set(flat) == raw.keys() == frozen.keys() == rows.keys()
    frame = ns.nav.pd.concat(raw.values(), ignore_index=True)
    agg = ns.official.create_scene_aggregators(mappings, frame, ns.simulator.proposal_sampling)
    finalized = ns.official.compute_final_scores(agg)
    score = 100*float(ns.official.calculate_individual_mapping_scores(
        finalized[["token", "weight", "score"]], mappings)[0]["score"])
    base = finalized.set_index("token")
    coef, parents, group = {}, {}, {}
    error = []
    for g, (roots, pairs) in enumerate(mappings.items()):
        value = 0.
        for side, parent in enumerate(roots):
            children = [p[side] for p in pairs]
            total = math.fsum(float(base.at[t, "weight"]) for t in children)
            assert abs(total-1.) < EPS and rows[parent]["stage"] == 0
            for t in children:
                assert rows[t]["stage"] == 1
                parents[t], group[t] = parent, g
                coef[t] = 50./34 * float(base.at[parent, "score"]) * float(base.at[t, "weight"]) / total
                assert coef[t] >= 0
                value += 34 * coef[t] * float(base.at[t, "score"])
        error.append(abs(value - detail[g]))
    assert len(coef) == 776 and len(detail) == 34 and max(error) < EPS
    expected = read(QM/"summary.json")["scores"]["cf"]["hard"]
    assert abs(score-expected) < EPS and abs(score-41.26111677) < 1.e-8
    assert abs(score-math.fsum(coef[t]*float(base.at[t, "score"]) for t in coef)) < EPS
    files.extend([MARGIN/"hard_cf.json", MARGIN/"hard_cf.csv", QM/"summary.json",
                  Path(truth.__file__), Path(inspect.getfile(ns.official.SceneAggregator)),
                  Path(ns.official.__file__), ns.SPLITS/"navhard_two_stage.yaml"])
    print("cf reproduced", score, "max group error", max(error), flush=True)
    return (score, dict(cf=score, first22=scores[0], next12=scores[1], max_group_error=max(error)),
            mappings, rows, raw, base, coef, parents, group)


def checked_options(folder, n, rows, paths, files):
    report = read(folder/"native.json")
    packet = read(folder/"targets.json")
    verify(ROOT, report["refs"])
    verify(LAB, packet["refs"])
    assert report["data"] == sha(folder/"native.csv")
    assert report["targets"] == sha(folder/"targets.json")
    files.extend([folder/f for f in ("native.json", "native.csv", "targets.json")])
    tokens = packet["tokens"]
    items = csv_rows(folder/"native.csv")
    assert len(set(tokens)) == len(tokens) == n and len(items) == n*24
    options = {t: [] for t in tokens}
    binding = hashlib.sha256()
    for (t, k), row in zip(itertools.product(tokens, range(1, 25)), items, strict=True):
        assert row["token"] == t and int(row["action"]) == k
        stage = rows[t]["stage"]
        assert int(row["stage"]) == stage
        path = folder/"diagnostic"/"native"/str(k)/"rows"/(t+".pkl")
        payload = path.read_bytes()
        binding.update(hashlib.sha256(payload).digest())
        if min(float(row[key]) for key in KEYS) < 1.-EPS:
            continue
        record = pickle.loads(payload)
        metrics = diagnostic.inspect_record(record, t, stage, checksum(rows[t]["paths"][k]), paths[t])
        assert all(metrics[key] == float(row[key]) for key in KEYS)
        options[t].append(record["row"])
    assert binding.hexdigest() == report["cache_sha256_of_row_hashes"]
    assert sum(map(len, options.values())) == report["hard_pass"]
    assert sum(bool(v) for v in options.values()) == report["windows_with_pass"]
    return options


def pair_values(a, b, options, raw, base, coef):
    """Evaluate only scalar contribution tables for independent two-frame pairs."""
    left, right = [[raw[t], *options.get(t, ())] for t in (a, b)]
    frame = ns.nav.pd.concat([*left, *right], ignore_index=True)
    np = ns.nav.np
    for t in (a, b):
        subset = frame[frame.token == t]
        for key in ("start_point_x", "start_point_y", "start_time"):
            assert subset[key].nunique(dropna=False) == 1
    fixed = [ns.official.compute_final_scores(frame.assign(two_frame_extended_comfort=c))[
        "score"].to_numpy(dtype=float) for c in (0., 1.)]
    assert np.isfinite(fixed).all() and np.min(fixed) >= -EPS and np.max(fixed) <= 1.+EPS
    assert (fixed[0] <= fixed[1]+EPS).all()
    # The official comfort function indexes the supplied DataFrame by label.
    # Integer labels separate repeated copies of the two tokens, with no policy output.
    offset = len(left)
    scene = ns.official.SceneAggregator(a, b, frame, ns.simulator.proposal_sampling)
    grid = np.empty((len(left), len(right)))
    for i, j in np.ndindex(grid.shape):
        comfort = scene._compute_two_frame_comfort(i, offset+j)
        assert comfort in (0., 1.)
        vals = fixed[int(comfort)]
        grid[i, j] = coef[a]*vals[i] + coef[b]*vals[offset+j]
        if i == j == 0:
            for t, s in ((a, vals[0]), (b, vals[offset])):
                assert abs(s-float(base.at[t, "score"])) < EPS
                assert comfort == base.at[t, "two_frame_extended_comfort"]
    return grid, (fixed[1][0], fixed[1][offset])


def summarize(tokens, score, base, coef, parents, group, options, tables):
    repairable = [t for t in tokens if options[t]]
    children = [t for t in tokens if t in coef]
    eligible = {t for t in repairable if t in coef}
    assert all(float(base.at[t, "score"]) == 0. for t in tokens)
    # The fixed-score thought experiment is distinct from recomputing shared
    # comfort, which can move the unchanged partner's score in either direction.
    direct = math.fsum(coef[t] for t in children if t in eligible)
    extra = 0.
    gains = defaultdict(float)
    tested = 0
    for (a, b), (grid, comfort_max) in tables.items():
        if a not in eligible and b not in eligible:
            continue
        for t, sat in zip((a, b), comfort_max):
            if t not in eligible:
                extra += coef[t] * max(0., float(sat)-float(base.at[t, "score"]))
        allowed = grid[:None if a in eligible else 1, :None if b in eligible else 1]
        tested += allowed.size
        gains[group[a]] += float(allowed.max()-grid[0, 0])
    delta = math.fsum(gains.values())
    assert -EPS <= delta <= direct + extra + EPS
    return dict(windows=len(tokens), parents=len(tokens)-len(children), children=len(children),
                passing_alternatives=sum(len(options[t]) for t in tokens),
                repairable=len(repairable), repairable_parents=len(repairable)-len(eligible),
                repairable_children=len(eligible), groups_with_repairable_children=len({group[t] for t in eligible}),
                zero_parent_score=int(sum(base.at[parents[t], "score"] == 0. for t in eligible)),
                direct_gain_below_1e_6=sum(coef[t] < 1.e-6 for t in eligible),
                ideal_fixed_other_scores_delta=direct, ideal_fixed_other_scores=score+direct,
                upper_partner_comfort_delta=extra, upper_including_partner_comfort=score+direct+extra,
                exact_frozen_actions_delta=delta, exact_frozen_actions=score+delta,
                joint_configurations=tested, groups_gaining_above_1e_8=sum(34*d > 1.e-8 for d in gains.values()),
                group_score_deltas=[34*gains.get(g, 0.) for g in range(34)])


def main():
    initialize()
    files = [Path(diagnostic.__file__), A/"reactive_epdms.json"]
    runtime = read(A/"reactive_epdms.json")["source_sha256"]
    for path in (ns.SPLITS/"navhard_two_stage.yaml", Path(ns.official.__file__)):
        assert sha(path) == runtime[path.name]
    paths = {t: HARD/p for j in (1, 2) for t, p in read(HARD/f"stage{j}-cache.json")["paths"].items()}
    score, cf, mappings, rows, raw, base, coef, parents, group = baseline(paths, files)
    options = checked_options(OUT, 106, rows, paths, files)
    other = checked_options(OUT/"complement", 40, rows, paths, files)
    sets = dict(wa_blocked=list(options), complement=list(other), both=[*options, *other])
    options.update(other)
    targets = [t for t in rows if rows[t]["choices"]["history"]["action"] == 0
               and rows[t]["choices"]["cf"]["action"] == 0 and base.at[t, KEYS[1]] < 1.-EPS]
    assert len(targets) == len(options) == 146 and set(targets) == options.keys()
    tables = {(a, b): pair_values(a, b, options, raw, base, coef)
              for pairs in mappings.values() for a, b in pairs if options.get(a) or options.get(b)}
    reports = {}
    for name, tokens in sets.items():
        info = summarize(tokens, score, base, coef, parents, group, options, tables)
        reports[name] = info
        print(name, {k: v for k, v in info.items() if k != "group_score_deltas"}, flush=True)
    result = dict(source=sha(Path(__file__)), refs={p.resolve().relative_to(ROOT).as_posix():sha(p) for p in files},
                  baseline=cf, scenarios=reports, groups=34, order="22 main groups followed by 12 panel groups",
                  rule="Alternatives require all four native hard metrics >= 1 - 1e-10. All first-stage actions fixed.",
                  coefficient="50 / 34 * parent cf score * child weight / sum of weights on this side.",
                  ideal="Only repairable child scores set to 1. All other scores fixed, including paired partners.",
                  upper="Also relax the frozen partner's two-frame comfort to 1 in each affected pair.",
                  exact="Max over disjoint second-stage pairs. Each eligible member may keep cf or use a passing "
                        "alternative. Other actions stay frozen. Recompute official shared comfort and both scores.",
                  usage="Retrospective diagnostic only. No executable decisions or trajectory selections.")
    save(OUT/"weight.json", (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
