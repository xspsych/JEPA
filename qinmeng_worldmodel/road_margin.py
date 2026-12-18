"""Offline road-edge warning and optional bounded soft cost. Distances are in metres."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EdgeEvidence:
    minimum: np.ndarray
    clearance_after_buffer: np.ndarray
    predicted_exit: np.ndarray
    caution: np.ndarray
    first_warning_tick: np.ndarray
    cost: np.ndarray

    @property
    def review(self):
        return self.predicted_exit | self.caution


def adaptive_buffer(primary, alternate, base=.20, extra_limit=.20):
    """Disagreement proxy for offline tests, not a calibrated confidence bound."""
    primary, alternate = np.asarray(primary), np.asarray(alternate)
    if (primary.shape != alternate.shape or not np.isfinite(primary).all()
            or not np.isfinite(alternate).all() or not np.isfinite([base, extra_limit]).all()
            or min(base, extra_limit) < 0):
        raise ValueError("Expected aligned finite distances and nonnegative settings")
    return base + np.minimum(extra_limit, .5*np.abs(primary-alternate))


def assess(distance_m, buffer_m, cost_limit=.05):
    """Check every tick including the current pose. Last dimensions are time and four corners.

    Negative means outside. Zero is at the edge. The preference component uses
    future ticks only, so a shared initial state does not penalize recovery.
    """
    d = np.asarray(distance_m, dtype=float)
    margin = np.broadcast_to(np.asarray(buffer_m, dtype=float), d.shape)
    if (d.ndim < 2 or d.shape[-1] != 4 or d.shape[-2] < 2 or not np.isfinite(d).all()
            or not np.isfinite(margin).all() or (margin < 0).any()
            or not np.isfinite(cost_limit) or cost_limit < 0):
        raise ValueError("Need finite corner distances and nonnegative margins/costs")
    minimum = d.min(axis=(-2, -1))
    gap = (d-margin).min(axis=-1)
    below = gap < 0
    first = np.where(below.any(axis=-1), below.argmax(axis=-1), -1)
    # Saturate once at the edge. Existing risk and hard-rule checks remain independent.
    proximity = np.divide(margin - d.clip(min=0), margin, out=np.zeros_like(d), where=margin > 0)
    per_tick = proximity[..., 1:, :].clip(0, 1).max(axis=-1)**2
    cost = cost_limit*(.5*per_tick.max(axis=-1) + .5*per_tick.mean(axis=-1))
    outside = minimum < 0
    return EdgeEvidence(minimum, gap.min(axis=-1), outside, ~outside & below.any(axis=-1), first, cost)


def rerank(utility, feasible, cost, threshold):
    """Preserve the original eligibility mask and fallback, subtracting the bounded cost once."""
    u, mask, p = np.asarray(utility, float), np.asarray(feasible), np.asarray(cost, float)
    if (u.ndim != 2 or u.shape != mask.shape or p.shape != u.shape or u.shape[1] == 0
            or mask.dtype != bool or not mask[:, 0].all() or not np.isfinite(u).all()
            or not np.isfinite(p).all() or np.any(p < 0) or threshold < 0 or not np.isfinite(threshold)):
        raise ValueError("Invalid candidates or missing fallback")
    adjusted = np.where(mask, u-p, -np.inf)
    best = adjusted.argmax(axis=1)
    gain = adjusted[np.arange(len(best)), best] - adjusted[:, 0]
    return np.where(gain > threshold, best, 0)
