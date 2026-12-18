"""A two-state finite model and a small observation-only EM diagnostic learner."""
from dataclasses import dataclass, asdict
from fractions import Fraction as F
from .backend import KernelSet, FiniteBelief, fingerprint, path_laws
from .events import ProtocolError, Ref

PRIOR = (F(1, 2), F(1, 2))
MAX_BINARY_HORIZON = 6


@dataclass(frozen=True)
class Model:
    emission_one: tuple = (F(1, 5), F(4, 5))

    def __post_init__(self):
        values = tuple(F(v) for v in self.emission_one)
        if len(values) != 2 or any(not 0 < x < 1 for x in values):
            raise ProtocolError("Two nondegenerate emission probabilities required")
        object.__setattr__(self, "emission_one", values)

    @property
    def identity(self):
        return fingerprint(asdict(self))

    @staticmethod
    def transition(action):
        if action not in ("hold", "flip"):
            raise ProtocolError("Unknown input action")
        stay = F(4, 5) if action == "hold" else F(1, 5)
        return ((stay, 1-stay), (1-stay, stay))

    def kernel(self):
        tables = {}
        for action in ("hold", "flip"):
            t = self.transition(action)
            tables[action] = [[[t[i][j] * (1-self.emission_one[j]),
                                t[i][j] * self.emission_one[j]]
                               for j in range(2)] for i in range(2)]
        return KernelSet.build(tables, ("zero", "one"))


def replay(model, events):
    kernel = model.kernel()
    belief = FiniteBelief.start(PRIOR, 2, bits=None)
    for step, event in enumerate(events, 1):
        if event.step != step:
            raise ProtocolError("Recovery history has an unregistered gap")
        belief = belief.advance(kernel.table(event.action), event.symbol)
    return belief.probability


def forecast(model, belief, actions):
    actions = tuple(actions)
    if not 1 <= len(actions) <= MAX_BINARY_HORIZON:
        raise ProtocolError(f"Registered horizon is 1..{MAX_BINARY_HORIZON}")
    kernel = model.kernel()
    return tuple(sorted(path_laws([kernel.table(a) for a in actions], belief)[-1].items()))


@dataclass(frozen=True)
class DomainModel:
    domain: str
    version: str
    parameters_json: str

    @property
    def identity(self):
        return fingerprint(asdict(self))


@dataclass(frozen=True)
class Checkpoint:
    model: Model | DomainModel = Model()
    parent: str = "root"
    updates: int = 0
    dependencies: tuple[Ref, ...] = ()
    sufficient_statistics: tuple = ()

    def __post_init__(self):
        if type(self.model) not in (Model, DomainModel) or type(self.updates) is not int or self.updates < 0:
            raise ProtocolError("Invalid model or update counter")
        object.__setattr__(self, "dependencies", tuple(sorted(set(tuple(r) for r in self.dependencies))))
        object.__setattr__(self, "sufficient_statistics",
                           tuple(tuple(row) for row in self.sufficient_statistics))

    @property
    def identity(self):
        return fingerprint(asdict(self))


def fit_once(checkpoint, events, selected_refs=None):
    """One smoothed EM step; no simulator states, oracle labels, or dream targets.

    Transition law is a declared prior. Float arithmetic is confined to fitting;
    the fitted emissions are bounded rational parameters, not certified estimates.
    """
    events = tuple(events)
    if not any(e.kind == "measured" for e in events):
        raise ProtocolError("No mature measured labels")
    q = tuple(float(x) for x in checkpoint.model.emission_one)
    forwards = [(0.5, 0.5)]
    emissions, transitions = [], []
    for event in events:
        t = tuple(tuple(float(x) for x in row) for row in Model.transition(event.action))
        likelihood = tuple(1.0 if event.symbol is None else
                           (q[j] if event.symbol else 1-q[j]) for j in range(2))
        weights = tuple(sum(forwards[-1][i]*t[i][j] for i in range(2))*likelihood[j]
                        for j in range(2))
        total = sum(weights)
        forwards.append(tuple(x/total for x in weights))
        transitions.append(t)
        emissions.append(likelihood)
    successes, totals = [1.0, 1.0], [2.0, 2.0]  # Fixed Beta(1,1) pseudo-counts.
    backward = (1.0, 1.0)
    for k in range(len(events)-1, -1, -1):
        weights = tuple(forwards[k+1][j]*backward[j] for j in range(2))
        norm = sum(weights)
        if events[k].kind == "measured" and (selected_refs is None or events[k].ref in selected_refs):
            for j in range(2):
                responsibility = weights[j]/norm
                totals[j] += responsibility
                successes[j] += responsibility*events[k].symbol
        b = tuple(sum(transitions[k][i][j]*emissions[k][j]*backward[j]
                      for j in range(2)) for i in range(2))
        backward = tuple(x/max(b) for x in b)
    fitted = tuple(F(min(0.95, max(0.05, s/n))).limit_denominator(10000)
                   for s, n in zip(successes, totals))
    dependencies = tuple(sorted(set(checkpoint.dependencies) | {e.ref for e in events}))
    return Checkpoint(Model(fitted), checkpoint.identity, checkpoint.updates+1,
                      dependencies, (tuple(successes), tuple(totals)))
