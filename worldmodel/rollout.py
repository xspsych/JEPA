"""Read-only, open-loop scenarios from a single reconstructed belief."""
import json
from math import fsum, isclose, isfinite

from .domains import encode
from .events import ProtocolError
from .model import MAX_BINARY_HORIZON, forecast, replay


def capabilities(engine):
    if engine is None:
        return {"max_horizon": MAX_BINARY_HORIZON, "target": "observed_symbol", "unit": "binary"}
    domain = engine.domain
    return {"max_horizon": domain.rollout_horizon,
            "target": domain.rollout_target, "unit": domain.rollout_unit}


def prepare_scenarios(scenarios, horizon):
    if not horizon:
        raise ProtocolError("This domain has no rollout implementation")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Expected a nonempty list of scenarios")
    ids = set()
    prepared = []
    for scenario in scenarios:
        if not isinstance(scenario, dict) or set(scenario) != {"id", "actions"}:
            raise ValueError("Each scenario needs id and actions")
        name, actions = scenario["id"], scenario["actions"]
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError("Scenario ids must be nonempty and unique in the batch")
        if not isinstance(actions, list) or not 1 <= len(actions) <= horizon:
            raise ValueError(f"Scenario horizon must be in 1..{horizon}")
        ids.add(name)
        prepared.append((name, encode(actions)))
    return prepared


def _probability(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def _check_distribution(result, horizon):
    if not isinstance(result, dict) or set(result) != {"paths", "unresolved_mass"}:
        raise ProtocolError("Expected paths and unresolved_mass from rollout")
    paths, unresolved = result["paths"], result["unresolved_mass"]
    if not isinstance(paths, list) or not _probability(unresolved):
        raise ProtocolError("Invalid path list or unresolved mass")
    weights = [unresolved]
    for path in paths:
        if (not isinstance(path, dict) or set(path) != {"values", "probability"}
                or not isinstance(path["values"], list) or len(path["values"]) != horizon
                or not _probability(path["probability"])):
            raise ProtocolError("Invalid path, horizon or probability")
        weights.append(path["probability"])
    if not isclose(fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ProtocolError("Path probabilities and unresolved mass must sum to one")
    # Detach plugin-owned objects and reject nonfinite values in structured readouts.
    return json.loads(encode(result))


def compute_scenarios(engine, model, history, scenarios, seed):
    if engine is None:
        belief = replay(model, history)
    else:
        state_json = encode(engine.replay(model, history))
    branches = []
    for name, action_json in scenarios:
        actions = json.loads(action_json)
        if engine is None:
            law = forecast(model, belief, actions)
            result = {"paths": [{"values": list(path), "probability": float(p)} for path, p in law],
                      "unresolved_mass": 0.0}
        else:
            domain = engine.domain
            for action in actions:
                domain.check_rollout_action(action)
            # Each branch may mutate its private working state and parameters.
            result = domain.rollout(json.loads(model.parameters_json), json.loads(state_json), actions, seed)
        requested_actions = json.loads(action_json)
        branches.append({"id": name, "actions": requested_actions,
                         **_check_distribution(result, len(requested_actions))})
    return branches
