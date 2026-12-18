"""Causal interaction memory in the observed vehicle's body frame. No outcomes past the cutoff."""
from dataclasses import dataclass
import numpy as np


def basis(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def actor_boxes(frame, actor):
    for other, box in frame["actors"].items():
        if other != actor:
            yield other, box
    yield None, np.r_[frame["ego"][:3], 4.8, 2., 0.]


def interaction(previous, now, actor):
    """One second of motion ending at now. Keep the same lead ID when measuring closure."""
    box = now["actors"][actor]
    old = previous["actors"][actor]
    dt = now["t"] - previous["t"]
    if not .69 <= dt <= 1.31:
        raise ValueError("Expected a continuous two-step measurement")
    ids, others = zip(*actor_boxes(now, actor))
    others = np.asarray(others)
    axes = basis(box[2])
    x, y = ((others[:, :2] - box[:2]) @ axes).T
    speed = np.linalg.norm(box[:2] - old[:2]) / dt
    forward = (x > 0) & (x < 45) & (np.abs(y) <= 2.25) & (np.cos(others[:, 2]-box[2]) > .5)
    gap, closing, seen = 45., 0., 0.
    if forward.any():
        j = np.argmin(np.where(forward, x, np.inf))
        key = ids[j]
        gap = max(0., x[j] - (box[3] + others[j, 3]) / 2.)
        same = previous["ego"] if key is None else previous["actors"].get(key)
        if same is not None:
            old_x = (same[:2] - old[:2]) @ axes[:, 0]
            closing = np.clip((old_x-x[j])/dt, -12, 12)
            seen = 1.
    side = (np.abs(y) > 2.25) & (np.abs(y) < 6.)
    clearance = np.maximum(0., np.abs(x) - (box[3] + others[:, 3]) / 2.)
    left = np.min(clearance[side & (y > 0)], initial=15.)
    right = np.min(clearance[side & (y < 0)], initial=15.)
    return np.array([speed, gap, closing, seen, left, right])


@dataclass(frozen=True)
class Encounter:
    start: float
    end: float
    situation: np.ndarray
    delta_speed: float
    lateral: float
    space_change: np.ndarray


def observe_action(before, now, after, actor):
    """An episode must have an observed outcome before it can enter memory."""
    context = interaction(before, now, actor)
    later = interaction(now, after, actor)
    box = now["actors"][actor]
    step = after["actors"][actor][:2] - box[:2]
    lateral = step @ basis(box[2])[:, 1] / (after["t"] - now["t"])
    return Encounter(before["t"], after["t"], context, later[0]-context[0], lateral,
                     later[4:6]-context[4:6])


def summarize(records, current):
    """Describe actions, opportunities, and responses to past situations like this one."""
    if not records:
        raise ValueError("No resolved actions")
    conditions = np.stack([r.situation for r in records])
    speed, gap, closing, seen, left, right = conditions.T
    changes = np.array([r.delta_speed for r in records])
    lat = np.array([r.lateral for r in records])
    space = np.stack([r.space_change for r in records])
    braking, accelerating = changes < -1.5, changes > 1.5
    shift = np.abs(lat) > .6
    signed = np.sign(lat[shift])
    switches = np.count_nonzero(np.diff(signed))
    pressure = (seen > 0) & (gap < 20) & (closing > 1.)
    open_side = np.where(lat > 0, left, right) >= 5.
    towards_open = shift & open_side
    opening = np.where(lat > 0, space[:,0], space[:,1]) > 2.
    scales = np.array([4., 10., 2., 1., 6., 6.])
    distance = np.mean(((conditions-current)/scales)**2, axis=1)
    ages = np.array([records[-1].end - r.end for r in records])
    weights = np.exp(-.5*distance - ages/12.)
    # Shrink averages with little support, returning the support separately.
    responses = weights @ np.column_stack([braking, accelerating, shift, changes, lat, np.abs(lat)])
    responses /= 1. + weights.sum()
    return np.r_[len(records), braking.mean(), accelerating.mean(), shift.mean(),
                 switches, switches/max(1,len(signed)-1), np.mean(pressure),
                 np.sum(pressure & braking)/(1.+pressure.sum()), np.mean(towards_open),
                 np.mean(shift & opening), np.mean(gap), np.std(gap), np.mean(closing),
                 np.mean(np.abs(space)), np.std(speed), np.mean(changes), changes[-1],
                 np.mean(np.abs(lat)), lat[-1], weights.sum(), responses]


def describe(history, actor, horizons=(6,12,30)):
    """Separate the four recent observations from older, completed non-overlapping actions."""
    if len(history) < 9 or any(actor not in frame["actors"] for frame in history):
        raise ValueError("Incomplete identity history")
    t = np.array([f["t"] for f in history])
    if not np.all((np.diff(t) >= .35) & (np.diff(t) <= .65)):
        raise ValueError("Discontinuous timestamps")
    if any(f.get("available", f["t"]) > history[-1].get("available", t[-1]) for f in history):
        raise ValueError("History not yet available")
    old = history[:-4]
    current = interaction(history[-3], history[-1], actor)
    first = interaction(history[-4], history[-2], actor)
    recent = np.r_[current, current-first,
                   np.sin(history[-1]["actors"][actor][2]-history[-3]["actors"][actor][2])]
    records = []
    for end in range(len(old)-1, 3, -2):
        if old[-1]["t"] - old[end-4]["t"] > max(horizons) + .25:
            break
        records.append(observe_action(old[end-4],old[end-2],old[end],actor))
    records.reverse()
    if not records or records[-1].end >= history[-4]["t"]:
        raise ValueError("History does not precede the recent window")
    summaries = {}
    for seconds in horizons:
        matched = [r for r in records if old[-1]["t"]-r.start <= seconds+.25]
        summaries[seconds] = summarize(matched, current)
    return recent, summaries
