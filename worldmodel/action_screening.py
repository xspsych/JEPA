"""Certified maximization of finite, frozen, action-conditional expectations.

Endpoints and queried scores are exact values of the supplied scalars. A caller
using a real-valued geometric or physical target must enclose its own numerical
errors before supplying bounds. Model and input identifiers bind the caller's
scoring contract, including precision, versions and candidate ordering.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
import json
from numbers import Integral
from time import perf_counter


def _number(value):
    if isinstance(value, bool):
        raise ValueError("Expected a finite numeric scalar")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    try:
        return Fraction(*value.as_integer_ratio())
    except (AttributeError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Expected a finite numeric scalar") from exc


def _json_value(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _prepare(weights, bounds, model_id, input_id, scope):
    if not all(isinstance(s, str) and s.strip() for s in (model_id, input_id, scope)):
        raise ValueError("Supply nonempty frozen model_id, input_id and scope")
    weights = tuple(tuple(map(_number, row)) for row in weights)
    bounds = tuple(tuple((_number(l), _number(u)) for l, u in row) for row in bounds)
    if not weights or len(weights) != len(bounds):
        raise ValueError("Expected a nonempty matching action dimension")
    normalized = []
    for row, limits in zip(weights, bounds):
        total = sum(row)
        if len(row) != len(limits) or total <= 0 or min(row) < 0:
            raise ValueError("Expected matching scenarios and nonnegative weights with positive sum")
        if any(l > u for l, u in limits):
            raise ValueError("Reversed score bounds")
        normalized.append(tuple(w / total for w in row))
    payload = _json_value((model_id, input_id, scope, weights, bounds))
    fingerprint = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return tuple(normalized), bounds, fingerprint


@dataclass(frozen=True)
class TraceStep:
    kind: str
    action: int
    item: int | None = None
    value: Fraction | None = None
    interval: tuple | None = None
    witness: int | None = None
    witness_lower: Fraction | None = None


@dataclass(frozen=True)
class ScreeningResult:
    model_id: str
    input_id: str
    scope: str
    fingerprint: str
    ties: str
    budget: int | None
    action: int | None
    certified: bool
    possible: tuple
    intervals: tuple
    gap: Fraction | None
    evaluated: tuple
    remaining_mass: tuple
    reason: str
    detail: str
    trace: tuple | None
    elapsed_seconds: float

    @property
    def value_optimal(self):
        return self.gap == 0

    def to_dict(self):
        """Return a JSON-safe certificate; rational quantities are exact strings."""
        return {**_json_value(asdict(self)), "value_optimal": self.value_optimal}

    @classmethod
    def from_dict(cls, data):
        """Restore the exact endpoints and query log from a saved certificate."""
        values = dict(data)
        optimal = values.pop("value_optimal")
        def interval(pair):
            l, u = pair
            return Fraction(l), Fraction(u)
        if values["trace"] is not None:
            steps = []
            for raw in values["trace"]:
                step = dict(raw)
                for field in ("value", "witness_lower"):
                    if step[field] is not None:
                        step[field] = Fraction(step[field])
                if step["interval"] is not None:
                    step["interval"] = interval(step["interval"])
                steps.append(TraceStep(**step))
            values["trace"] = tuple(steps)
        values["intervals"] = tuple(map(interval, values["intervals"]))
        values["possible"] = tuple(values["possible"])
        values["evaluated"] = tuple(map(tuple, values["evaluated"]))
        values["remaining_mass"] = tuple(map(Fraction, values["remaining_mass"]))
        if values["gap"] is not None:
            values["gap"] = Fraction(values["gap"])
        result = cls(**values)
        if result.value_optimal != optimal:
            raise ValueError("Serialized value_optimal flag disagrees with gap")
        return result


def _decision(intervals, ties):
    """Derive the recommendation from outer bounds, including canonical ties."""
    action = max(range(len(intervals)), key=lambda a: intervals[a][0])
    lower = intervals[action][0]
    possible = tuple(a for a, (_, u) in enumerate(intervals) if u >= lower)
    others = [a for a in possible if a != action]
    gap = max((intervals[a][1] - lower for a in others), default=Fraction(0))
    certified = gap == 0
    if ties == "first":
        certified = certified and all(a > action for a in others)
    elif ties == "all" and others:
        certified = all(intervals[a] == (lower, lower) for a in possible)
    return action, possible, gap, certified


def screen_actions(weights, bounds, evaluate, *, model_id, input_id, scope,
                   budget=None, ties="first", trace=True):
    """Evaluate only requested (action, item) pairs, in widest-weighted-first order.

    budget counts distinct scalar queries. ties='first' uses frozen action order;
    'any' certifies one winner, 'all' certifies the entire set in result.possible.
    value_optimal can be true before the requested tie policy has been established.
    On a refuted bound, revoke that certificate and score every cell if budget
    permits. A nonfinite score or failed query yields an unresolved result.
    Malformed inputs fail before any query is made.
    """
    start = perf_counter()
    if ties not in ("any", "first", "all"):
        raise ValueError("ties must be any, first or all")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("budget must be a nonnegative integer")
    weights, bounds, fingerprint = _prepare(weights, bounds, model_id, input_id, scope)
    intervals, order = [], []
    remaining = [Fraction(1) for _ in weights]
    visited = {}
    steps = [] if trace else None
    for row, limits in zip(weights, bounds):
        intervals.append((sum(w*l for w, (l, _) in zip(row, limits)),
                          sum(w*u for w, (_, u) in zip(row, limits))))
        widths = [w*(u-l) for w, (l, u) in zip(row, limits)]
        # Pop the largest width. For identical widths pop the smallest index.
        order.append(sorted((width, -i) for i, width in enumerate(widths) if width))
    live = set(range(len(weights)))

    def finish(action, certified, possible, current, gap, reason, detail=""):
        return ScreeningResult(model_id, input_id, scope, fingerprint, ties, budget,
                               action, certified, possible, tuple(current), gap, tuple(visited),
                               tuple(remaining), reason, detail, None if steps is None else tuple(steps),
                               perf_counter() - start)

    def unresolved(detail):
        return finish(None, False, tuple(range(len(weights))), (), None, "unresolved", detail)

    def read(a, i):
        value = _number(evaluate(a, i))
        visited[a, i] = value
        remaining[a] -= weights[a][i]
        return value

    def fallback(detail):
        needed = sum(len(row) for row in weights)
        if budget is not None and needed > budget:
            return unresolved(detail + "; insufficient budget for full evaluation")
        try:
            for a, row in enumerate(weights):
                for i in range(len(row)):
                    if (a, i) not in visited:
                        read(a, i)
        except Exception as exc:
            return unresolved(f"{detail}; full evaluation failed: {exc}")
        exact = [sum(w*visited[a, i] for i, w in enumerate(row)) for a, row in enumerate(weights)]
        full = tuple((q, q) for q in exact)
        winner, possible, gap, certified = _decision(full, ties)
        if steps is not None:
            steps[:] = [TraceStep("full", a, i, value) for (a, i), value in visited.items()]
        return finish(winner, certified, possible, full, gap, "fallback_exact", detail)

    while True:
        leader, possible, gap, certified = _decision(intervals, ties)
        for a in sorted(live.difference(possible)):
            if steps is not None:
                steps.append(TraceStep("prune", a, interval=intervals[a], witness=leader,
                                       witness_lower=intervals[leader][0]))
            live.remove(a)
        if certified:
            return finish(leader, True, possible, intervals, gap, "certified")
        if budget is not None and len(visited) >= budget:
            return finish(leader, False, possible, intervals, gap, "budget")
        rivals = [a for a in possible if a != leader]
        if gap == 0 and ties == "first":
            rivals = [a for a in rivals if a < leader]
        if gap == 0 and ties == "all" and intervals[leader][0] == intervals[leader][1]:
            rivals = [a for a in rivals if intervals[a][0] < intervals[leader][0]]
        rival = max(rivals, key=lambda a: intervals[a][1])
        # Each row is ordered by normalized contribution to this action's width.
        _, neg_a, neg_i = max((order[a][-1][0], -a, order[a][-1][1])
                              for a in (leader, rival) if order[a])
        a, i = -neg_a, -neg_i
        order[a].pop()
        try:
            value = read(a, i)
        except Exception as exc:
            return unresolved(f"Score query ({a}, {i}) failed: {exc}")
        l, u = bounds[a][i]
        if not l <= value <= u:
            return fallback(f"Score outside declared interval at ({a}, {i})")
        w = weights[a][i]
        low, high = intervals[a]
        intervals[a] = (low + w*(value-l), high - w*(u-value))
        if steps is not None:
            steps.append(TraceStep("score", a, i, value, intervals[a]))


def audit_trace(result, weights, bounds, scores, *, model_id, input_id, scope):
    """Independently replay each endpoint and witness against a full frozen score table."""
    if isinstance(result, dict):
        result = ScreeningResult.from_dict(result)
    weights, bounds, fingerprint = _prepare(weights, bounds, model_id, input_id, scope)
    def require(test, message):
        if not test:
            raise ValueError(f"Certificate audit failed: {message}")
    require((result.model_id, result.input_id, result.scope, result.fingerprint) ==
            (model_id, input_id, scope, fingerprint), "frozen inputs differ")
    require(result.ties in ("any", "first", "all"), "unknown tie policy")
    require(result.trace is not None and result.action is not None, "missing trace or unresolved input")
    scores = tuple(tuple(map(_number, row)) for row in scores)
    require(tuple(map(len, scores)) == tuple(map(len, weights)), "score table shape")
    exact = tuple(sum(w*v for w, v in zip(row, values)) for row, values in zip(weights, scores))
    known, removed = {}, set()
    is_full = result.reason == "fallback_exact"
    def endpoints(a):
        low = high = Fraction(0)
        for i, w in enumerate(weights[a]):
            l, u = bounds[a][i]
            if (a, i) in known:
                l = u = known[a, i]
            low += w*l
            high += w*u
        return low, high
    if not is_full:
        require(all(l <= v <= u for row, limits in zip(scores, bounds)
                    for v, (l, u) in zip(row, limits)), "reference score outside original bounds")
    for step in result.trace:
        a, i = step.action, step.item
        require(0 <= a < len(weights) and a not in removed, "invalid or previously pruned action")
        if step.kind == "prune" and not is_full:
            b = step.witness
            require(b is not None and 0 <= b < len(weights) and b not in removed, "invalid witness")
            require(step.interval == endpoints(a) and step.witness_lower == endpoints(b)[0] and
                    step.interval[1] < step.witness_lower and exact[a] < exact[b], "prune witness")
            removed.add(a)
        else:
            require(step.kind == ("full" if is_full else "score") and i is not None
                    and 0 <= i < len(weights[a]) and (a, i) not in known, "invalid score event")
            require(scores[a][i] == step.value, "changed score")
            known[a, i] = scores[a][i]
            if not is_full:
                lo, hi = endpoints(a)
                require(step.interval == (lo, hi) and lo <= exact[a] <= hi, "updated interval")
    require(tuple(known) == result.evaluated, "query order")
    require(result.budget is None or len(known) <= result.budget, "budget exceeded")
    if is_full:
        require(len(known) == sum(map(len, weights)), "incomplete full fallback")
    final = tuple(endpoints(a) for a in range(len(weights)))
    action, possible, gap, certified = _decision(final, result.ties)
    require((result.action, result.possible, result.gap, result.certified, result.intervals) ==
            (action, possible, gap, certified, final), "final certificate")
    if not is_full:
        require(removed == set(range(len(weights))).difference(possible), "missing prune witnesses")
        require(result.reason == ("certified" if certified else "budget"), "stop reason")
        require(certified or len(known) == result.budget, "budget stop before budget exhaustion")
    mass = tuple(sum((w for i, w in enumerate(row) if (a, i) not in known), Fraction(0))
                 for a, row in enumerate(weights))
    require(result.remaining_mass == mass and max(exact)-exact[action] <= gap, "remaining mass or regret")
    if certified:
        winners = tuple(a for a, q in enumerate(exact) if q == max(exact))
        require(action in winners and (result.ties != "first" or action == winners[0])
                and (result.ties != "all" or possible == winners), "incorrect tie answer")
    return True
