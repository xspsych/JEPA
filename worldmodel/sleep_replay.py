"""Frozen two-step action contrasts and source-addressed wake replay."""
from dataclasses import replace
from math import isfinite
from random import Random

from .domains import Domain, encode
from .events import ProtocolError
from .memory import MemoryItem, curate
from .rollout import compute_scenarios


def check_replay_config(engine, policy, windows, seed):
    if policy not in ("off", "random", "counterfactual"):
        raise ValueError("sleep_replay must be off, random or counterfactual")
    if type(windows) is not int or windows < 1 or type(seed) is not int or seed < 0:
        raise ValueError("replay_windows must be positive and replay_seed nonnegative integers")
    if policy != "off" and engine:
        domain = engine.domain
        if (len(domain.actions) < 2 or domain.rollout_horizon < 2
                or type(domain).train_replay is Domain.train_replay
                or type(domain).sleep_contrast is Domain.sleep_contrast):
            raise ValueError("Sleep replay requires two actions, two-step rollout, sleep_contrast and train_replay")


def _binary_contrast(recorded, alternative):
    left, right = ({tuple(p["values"]): p["probability"] for p in law["paths"]}
                   for law in (recorded, alternative))
    return sum(abs(left.get(path, 0) - right.get(path, 0)) for path in left.keys() | right.keys()) / 2


def curate_replay(engine, checkpoint, events, cutoff, policy, windows, seed):
    pack = engine.curate(checkpoint, events, cutoff) if engine else curate(checkpoint, events, cutoff)
    actions = engine.actions if engine else ("hold", "flip")
    contrast = engine.domain.sleep_contrast if engine else _binary_contrast
    # A retrospective reconstruction only uses an unambiguous, earlier prefix.
    # A revision to an older step may have arrived after this candidate window.
    eligible = []
    latest_prefix = 0
    for start in range(0, len(events)-1, 2):
        first, second = events[start:start+2]
        if (first.kind == second.kind == "measured" and first.revision == second.revision == 1
                and latest_prefix < first.available < second.available):
            eligible.append(start)
        latest_prefix = max(latest_prefix, first.available, second.available)
    rng = Random(f"{seed}:{cutoff}")
    pool = rng.sample(eligible, min(4*windows, len(eligible)))
    probes = []
    for start in pool:
        first, second = events[start:start+2]
        alternative = rng.choice([a for a in actions if a != first.action])
        scenarios = [("recorded", encode([first.action, second.action])),
                     ("alternative", encode([alternative, second.action]))]
        branch_seed = rng.getrandbits(32)
        laws = compute_scenarios(engine, checkpoint.model, events[:start], scenarios, branch_seed)
        score = contrast(*laws)
        if type(score) not in (float, int) or not isfinite(score) or score < 0:
            raise ProtocolError("Sleep contrast must be a finite nonnegative score")
        probes.append({"refs": [first.ref, second.ref], "start_step": first.step,
                       "score": score, "seed": branch_seed, "scenarios": laws})
    count = min(windows, len(probes))
    selected = probes[:count]
    if policy == "counterfactual" and count:
        # Keep one uniformly proposed window for exploration when the budget permits.
        explore = int(count > 1)
        selected = probes[:explore] + sorted(probes[explore:], key=lambda p: -p["score"])[:count-explore]
    refs = [ref for probe in selected for ref in probe["refs"]]
    report = {"policy": policy, "seed": seed, "cutoff": cutoff, "generator": checkpoint.identity,
              "eligible_windows": len(eligible), "window_budget": windows, "probes": probes,
              "selected_refs": refs}
    sources = tuple(e.ref for e in events) + checkpoint.dependencies
    item = MemoryItem("replay_selection", sources, encode(report))
    return replace(pack, items=pack.items+(item,))
