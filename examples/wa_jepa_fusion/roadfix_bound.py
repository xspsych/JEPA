"""Post-hoc scalar bounds for the complete 146-window bank, including both parents."""
import itertools
import json
import math
from pathlib import Path
import pickle

import roadfix_weight as w
from roadfix_weight import EPS, HARD, KEYS, OUT, QM, ROOT, initialize, ns, read, save, sha


def options_with_flags(folder, count, rows, paths, files):
    options = w.checked_options(folder, count, rows, paths, files)
    report = read(folder/"native.json")
    repaired = {tuple(p) for p in report["numeric_repairs"]}
    # The first slot always preserves the signed cf row, including any existing retry.
    flags = {t: [False] for t in options}
    for row in w.csv_rows(folder/"native.csv"):
        if min(float(row[key]) for key in KEYS) < 1.-EPS:
            continue
        t, k = row["token"], int(row["action"])
        record = pickle.loads((folder/"diagnostic"/"native"/str(k)/"rows"/(t+".pkl")).read_bytes())
        fix = record.get("numeric_repair")
        assert bool(fix) == ((t, k) in repaired)
        if fix:
            assert fix["method"] == "nuplan_trim_exact_endpoint" and not fix["upstream_valid"]
        flags[t].append(bool(fix))
    assert all(len(flags[t]) == len(options[t])+1 for t in options)
    return options, flags, len(repaired)


def child_tables(pairs, options, raw, base):
    # Each pair's two scores depend on the two local actions, never on the
    # parent endpoint. Verify start-point invariance before separating weights.
    np = ns.nav.np
    tables = {}
    for a, b in pairs:
        if not (options.get(a) or options.get(b)):
            tables[a, b] = tuple(np.asarray([[float(base.at[t, "score"])]]) for t in (a, b))
            continue
        tables[a, b] = tuple(w.pair_values(a, b, options, raw, base, {a: x, b: 1.-x})[0]
                             for x in (1., 0.))
    return tables


def conditional_frame(roots, pairs, first, raw):
    """Recompute the official parent comfort, endpoints and all sibling weights."""
    data = ns.nav.pd.concat([*first, *(raw[t] for pair in pairs for t in pair)], ignore_index=True)
    joint = ns.official.create_scene_aggregators({roots: pairs}, data, ns.simulator.proposal_sampling)
    return ns.official.compute_final_scores(joint).set_index("token")[["score", "weight"]]


def conditional_bound(roots, pairs, frame, tables, allowed):
    np = ns.nav.np
    coeff = {}
    for side, root in enumerate(roots):
        den = math.fsum(float(frame.at[p[side], "weight"]) for p in pairs)
        assert abs(den-1.) < EPS
        for p in pairs:
            t = p[side]
            coeff[t] = 50.*float(frame.at[root, "score"])*float(frame.at[t, "weight"])/den
            assert coeff[t] >= 0.
    verify = frame.copy()
    terms = []
    for a, b in pairs:
        x, y = tables[a, b]
        assert abs(x[0, 0]-frame.at[a, "score"]) < EPS and abs(y[0, 0]-frame.at[b, "score"]) < EPS
        keep = np.outer(allowed[a], allowed[b])
        grid = coeff[a]*x + coeff[b]*y
        value = float(grid[keep].max())
        terms.append(value)
        # Only scalar scores are needed. Averaging scores across exact ties
        # preserves the linear objective without reconstructing any trajectory.
        maximal = keep & (grid == value)
        verify.at[a, "score"] = float(x[maximal].mean())
        verify.at[b, "score"] = float(y[maximal].mean())
    total = math.fsum(terms)
    official = ns.official.calculate_individual_mapping_scores(verify.reset_index(), {roots: pairs})
    error = abs(total-100.*float(official[0]["score"]))
    assert error < EPS, error
    return total, error


def summarize(groups, baseline):
    score = math.fsum(groups)/len(groups)
    return dict(score=score, delta=score-baseline, first22=math.fsum(groups[:22])/22,
                next12=math.fsum(groups[22:])/12, group_scores=groups)


def main():
    initialize()
    prior = read(OUT/"weight.json")
    assert prior["source"] == sha(Path(w.__file__))
    w.verify(ROOT, prior["refs"])
    files = [Path(w.__file__), OUT/"weight.json"]
    paths = {t: HARD/p for j in (1, 2) for t, p in read(HARD/f"stage{j}-cache.json")["paths"].items()}
    score, cf, mappings, rows, raw, base, _, _, _ = w.baseline(paths, files)
    wa, flags, retries_a = options_with_flags(OUT, 106, rows, paths, files)
    rest, extra, retries_b = options_with_flags(OUT/"complement", 40, rows, paths, files)
    options, flags = {**wa, **rest}, {**flags, **extra}
    assert set(options) == {t for t in rows if rows[t]["choices"]["history"]["action"] == 0
                            and rows[t]["choices"]["cf"]["action"] == 0 and base.at[t, KEYS[1]] < 1.-EPS}
    assert len(options) == 146
    old_retries = set()
    for suffix in ("", "panel"):
        prior_file = QM/suffix/"results.json"
        files.append(prior_file)
        old_retries.update(read(prior_file)["results"]["all"]["cf"]["endpoint_repairs"])
    assert old_retries <= rows.keys()
    all_windows = set(options)
    roots_all = {t for roots in mappings for t in roots}
    eligible = {t for t in options if options[t]}
    scenarios = {"cf": set(), "children_only": all_windows-roots_all, "parents_only": all_windows & roots_all,
                 "wa_blocked": set(wa), "complement": set(rest), "both": all_windows,
                 "without_repaired_alternatives": all_windows}
    masks = {name: {t: [j == 0 or (t in active and not (
                    name == "without_repaired_alternatives" and repaired))
                    for j, repaired in enumerate(flags.get(t, [False]))] for t in rows}
             for name, active in scenarios.items()}
    results = {name: [] for name in scenarios}
    errors, clean, changed_root_groups = [], [], []
    parent_pairs = child_pairs = 0
    for g, (roots, pairs) in enumerate(mappings.items()):
        tokens = {t for pair in (roots, *pairs) for t in pair}
        if not tokens & old_retries:
            clean.append(g)
        if set(roots) & eligible:
            changed_root_groups.append(g)
        tables = child_tables(pairs, options, raw, base)
        child_pairs += sum(x.size for x, _ in tables.values())
        values = {name: [] for name in scenarios}
        left, right = [[raw[t], *options.get(t, ())] for t in roots]
        for (i, now), (j, previous) in itertools.product(enumerate(left), enumerate(right)):
            parent_pairs += 1
            frame = conditional_frame(roots, pairs, (now, previous), raw)
            for name, mask in masks.items():
                if mask[roots[0]][i] and mask[roots[1]][j]:
                    value, err = conditional_bound(roots, pairs, frame, tables, mask)
                    values[name].append(value)
                    errors.append(err)
        for name in scenarios:
            results[name].append(max(values[name]))
    totals = {name: summarize(groups, score) for name, groups in results.items()}
    assert abs(totals["cf"]["score"]-score) < EPS
    frozen = prior["scenarios"]["both"]
    assert abs(totals["children_only"]["score"]-frozen["exact_frozen_actions"]) < EPS
    assert all(abs((a-b)-d) < EPS for a, b, d in zip(results["children_only"], results["cf"],
                                                    frozen["group_score_deltas"], strict=True))
    for group_scores in results.values():
        assert all(v+EPS >= lo and v <= hi+EPS for v, lo, hi in
                   zip(group_scores, results["cf"], results["both"], strict=True))
    repair_free = {name: math.fsum(groups[i] for i in clean)/len(clean)
                   for name, groups in results.items()} if clean else {}
    bound = totals["both"]["score"]
    stats = dict(source=sha(Path(__file__)), refs={p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in files},
                 baseline=cf, windows=len(options), repairable=len(eligible), repairable_parents=len(eligible & roots_all),
                 passing_alternatives=sum(map(len, options.values())),
                 passing_parent_alternatives=sum(len(options[t]) for t in eligible & roots_all),
                 groups=34, parent_groups=len(changed_root_groups), order="22 main groups then 12 panel groups",
                 configurations=math.prod(len(v)+1 for v in options.values()),
                 evaluated_parent_pairs=parent_pairs, unique_child_pair_configurations=child_pairs,
                 native_mapping_checks=len(errors), max_mapping_error=max(errors), scenarios=totals,
                 parent_increment_over_children=bound-totals["children_only"]["score"],
                 parent_child_interaction=bound-totals["children_only"]["score"]-totals["parents_only"]["delta"],
                 endpoint_retries=dict(cf_windows=len(old_retries), cf_groups=34-len(clean),
                      alternative_rows=retries_a+retries_b, passing_alternatives=sum(sum(x) for x in flags.values()),
                      passing_parent_alternatives=sum(sum(flags[t]) for t in roots_all if t in flags),
                      score_drop_excluding_repaired_alternatives=bound-totals["without_repaired_alternatives"]["score"],
                      unaffected_cf_groups=len(clean), scores_on_unaffected_cf_groups=repair_free,
                      note="The sensitivity exclusion retains all original cf rows. The additional unaffected-group "
                           "subset excludes groups having any signed cf endpoint retry."),
                 method="For each independent group, enumerate its allowed parent pairs. Recompute parent paired "
                        "comfort and official child weights from the submitted endpoints. Sum independent maxima "
                        "of child-pair contributions using both official scores with shared two-frame comfort, "
                        "then take the best group total. Check every conditional total with native mapping aggregation.",
                 scope="Post-hoc finite upper bound only. Original cf or an alternative passing all four native hard "
                       "metrics on the 146 audited windows. No actions, choices or policy emitted.")
    save(OUT/"bound.json", (json.dumps(stats, indent=2, allow_nan=False)+"\n").encode())
    print("bounds", {name: v["score"] for name, v in totals.items()})
    print("parent increment", stats["parent_increment_over_children"], "error", max(errors))
    print("repairs", stats["endpoint_retries"])


if __name__ == "__main__":
    main()
