"""Empirical admission on paired, resolved forecasts. Domains supply their own loss."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean
from typing import Iterable

from .events import ProtocolError


@dataclass(frozen=True)
class CalibrationCase:
    issue_id: str
    issued_at: int
    resolved_at: int
    observed: bool
    candidate_loss: float | None
    incumbent_loss: float | None


@dataclass(frozen=True)
class CalibrationDecision:
    accepted: bool
    reason: str
    scored: int
    missing: int
    candidate_loss: float | None
    incumbent_loss: float | None


def assess_calibration(cases: Iterable[CalibrationCase], *, min_pairs: int,
                       slack: float = 0.0) -> CalibrationDecision:
    """Compare frozen versions on the same outcomes. The adapter binds versions and truth."""
    if type(min_pairs) is not int or min_pairs < 1:
        raise ProtocolError("min_pairs must be a positive integer")
    if type(slack) not in (int, float) or not isfinite(slack) or slack < 0:
        raise ProtocolError("slack must be finite and nonnegative")
    seen = set()
    candidate, incumbent = [], []
    for case in cases:
        if not isinstance(case.issue_id, str) or not case.issue_id or case.issue_id in seen:
            raise ProtocolError("Each calibration issue must have a distinct nonempty ID")
        seen.add(case.issue_id)
        if (type(case.issued_at) is not int or type(case.resolved_at) is not int
                or type(case.observed) is not bool or case.resolved_at < case.issued_at):
            raise ProtocolError("Invalid calibration clock or observation status")
        losses = case.candidate_loss, case.incumbent_loss
        if not case.observed:
            if losses != (None, None):
                raise ProtocolError("Missing outcomes cannot carry losses")
            continue
        if case.resolved_at == case.issued_at:
            raise ProtocolError("Observed outcome must become available after forecast publication")
        if any(type(x) not in (int, float) or not isfinite(x) for x in losses):
            raise ProtocolError("Both models need a finite loss on each observed issue")
        candidate.append(case.candidate_loss)
        incumbent.append(case.incumbent_loss)
    n = len(candidate)
    c = mean(candidate) if n else None
    s = mean(incumbent) if n else None
    if n < min_pairs:
        reason = "insufficient_pairs"
    else:
        reason = "accepted" if c <= s + slack else "higher_loss"
    return CalibrationDecision(reason == "accepted", reason, n, len(seen)-n, c, s)
