"""Public domain-computation interface and its adapter to the A/B protocol."""
from abc import ABC, abstractmethod
from collections import Counter
from math import isfinite
import json

from .events import DomainEvent, ProtocolError
from .memory import MemoryItem, MemoryPack
from .model import Checkpoint, DomainModel


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Domain(ABC):
    """Stateless, importable domain class. State and parameters cross the JSON boundary."""
    name: str
    version: str
    actions: tuple[str, ...]
    metric: str
    rollout_horizon = 0
    rollout_target = ""
    rollout_unit = ""

    @abstractmethod
    def initial(self):
        """Return initial JSON model parameters."""

    @abstractmethod
    def check(self, value):
        """Validate one nonmissing observation. Raise ValueError on invalid input."""

    @abstractmethod
    def train(self, parameters, history):
        """Return new JSON parameters from the immutable, visible event prefix."""

    @abstractmethod
    def assimilate(self, parameters, history):
        """Rebuild the current JSON state from the visible event prefix."""

    @abstractmethod
    def predict(self, parameters, state, action):
        """Return a JSON object describing a one-step forecast."""

    @abstractmethod
    def loss(self, prediction, observation):
        """Return a finite loss in the domain's declared metric. Lower is better."""

    def summarize(self, parameters, history):
        """Produce a JSON summary in sleep, with all source revisions tracked by the host."""
        return dict(Counter(event.kind for event in history))

    def check_rollout_action(self, action):
        """Override to validate structured or continuous hypothetical inputs."""
        if action not in self.actions:
            raise ValueError("Unregistered scenario action")

    def rollout(self, parameters, state, actions, seed):
        """Return weighted joint paths and any unresolved model probability mass."""
        raise NotImplementedError("Domain does not implement multi-step scenarios")

    def sleep_contrast(self, recorded, alternative):
        """Score two conditional path laws for retrospective replay selection."""
        raise NotImplementedError

    def train_replay(self, parameters, history, selected_refs):
        """Use the contiguous history as context and selected real revisions as targets."""
        raise NotImplementedError


class DomainEngine:
    event_type = DomainEvent
    max_horizon = 1

    def __init__(self, domain):
        if not isinstance(domain, Domain):
            raise TypeError("Expected a Domain instance")
        if not all(isinstance(v, str) and v for v in (domain.name, domain.version, domain.metric)):
            raise ValueError("Domain name, version and metric must be nonempty strings")
        if (not isinstance(domain.actions, tuple) or not domain.actions
                or not all(isinstance(a, str) and a for a in domain.actions)
                or len(set(domain.actions)) != len(domain.actions)):
            raise ValueError("Domain actions must be a nonempty tuple of distinct names")
        self.domain = domain
        self.actions = domain.actions
        if type(domain.rollout_horizon) is not int or domain.rollout_horizon < 0:
            raise ValueError("rollout_horizon must be a nonnegative integer")
        if domain.rollout_horizon and (type(domain).rollout is Domain.rollout or
                not all(isinstance(s, str) and s.strip() for s in (domain.rollout_target, domain.rollout_unit))):
            raise ValueError("An enabled rollout needs a method, target and unit")

    def model(self, parameters):
        return DomainModel(self.domain.name, self.domain.version, encode(parameters))

    def initial(self):
        return Checkpoint(self.model(self.domain.initial()))

    def event(self, step, available, action, value):
        if value is not None:
            self.domain.check(value)
        return DomainEvent(f"stream-{step}", step, available, action,
                           None if value is None else encode(value),
                           kind="missing" if value is None else "measured")

    def fit(self, checkpoint, events, selected_refs=None):
        if not any(e.kind == "measured" for e in events):
            raise ProtocolError("No mature measured labels")
        params = json.loads(checkpoint.model.parameters_json)
        if selected_refs is None:
            params = self.domain.train(params, events)
        else:
            params = self.domain.train_replay(params, events, selected_refs)
        refs = tuple(sorted(set(checkpoint.dependencies) | {e.ref for e in events}))
        return Checkpoint(self.model(params), checkpoint.identity, checkpoint.updates + 1, refs)

    def replay(self, model, events):
        state = self.domain.assimilate(json.loads(model.parameters_json), events)
        if state is None:
            raise ProtocolError("Domain could not recover a state")
        return json.loads(encode(state))

    def forecast(self, model, history, actions):
        state = self.replay(model, history)
        result = self.domain.predict(json.loads(model.parameters_json), state, actions[0])
        if not isinstance(result, dict):
            raise ProtocolError("Domain forecast must be a JSON object")
        return encode(result)  # Immutable even when held as a published prediction.

    def loss(self, law, event):
        loss = self.domain.loss(json.loads(law), event.value)
        if type(loss) not in (float, int) or not isfinite(loss):
            raise ProtocolError("Domain returned an invalid loss")
        return loss

    def curate(self, checkpoint, events, cutoff):
        refs = tuple(e.ref for e in events) + checkpoint.dependencies
        summary = self.domain.summarize(json.loads(checkpoint.model.parameters_json), events)
        items = [MemoryItem("summary", refs, encode(summary))]
        for action in self.actions:
            law = self.forecast(checkpoint.model, events, (action,))
            items.append(MemoryItem("scenario", refs, encode({
                "action": action, "prediction": json.loads(law), "kind": "prospective_scenario"})))
        return MemoryPack(checkpoint.identity, checkpoint.dependencies, cutoff,
                          tuple(items), checkpoint.model.identity)


class Temperature(Domain):
    """One-step room temperature in Celsius, using action-specific observed increments."""
    name = "temperature"
    version = "1"
    actions = ("idle", "heat", "cool")
    metric = "squared_error_celsius2"
    rollout_horizon = 64
    rollout_target = "model_mean_temperature"
    rollout_unit = "degC"

    def initial(self):
        return {"initial_celsius": 20.0, "delta": {"idle": 0.0, "heat": 0.5, "cool": -0.5}}

    def check(self, value):
        if (not isinstance(value, dict) or set(value) != {"celsius"}
                or type(value["celsius"]) not in (float, int) or not -100 <= value["celsius"] <= 200):
            raise ValueError('Expected {"celsius": number} in [-100,200]')

    def train(self, parameters, history):
        return self.train_replay(parameters, history, None)

    def train_replay(self, parameters, history, selected_refs):
        sums = {action: 0.0 for action in self.actions}
        counts = Counter()
        for old, new in zip(history, history[1:]):
            if selected_refs is not None and new.ref not in selected_refs:
                continue
            if old.value is not None and new.value is not None:
                sums[new.action] += new.value["celsius"] - old.value["celsius"]
                counts[new.action] += 1
        for action, count in counts.items():
            parameters["delta"][action] = sums[action] / count
        return parameters

    def assimilate(self, parameters, history):
        level = parameters["initial_celsius"]
        for e in history:
            level = level + parameters["delta"][e.action] if e.value is None else e.value["celsius"]
        return {"celsius": level}

    def predict(self, parameters, state, action):
        return {"mean_celsius": state["celsius"] + parameters["delta"][action]}

    def rollout(self, parameters, state, actions, seed):
        values = []
        for action in actions:
            level = self.predict(parameters, state, action)["mean_celsius"]
            values.append(level)
            state = {"celsius": level}
        return {"paths": [{"values": values, "probability": 1.0}], "unresolved_mass": 0.0}

    def sleep_contrast(self, recorded, alternative):
        return abs(recorded["paths"][0]["values"][-1] - alternative["paths"][0]["values"][-1])

    def loss(self, prediction, observation):
        return (prediction["mean_celsius"] - observation["celsius"]) ** 2
