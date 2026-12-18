"""Stateless WA-JEPA planner using only the NAVSIM AgentInput interface."""
import json
from pathlib import Path

import numpy as np
from eval.navsim_agent import WorldModelNavsimAgent
from navsim.common.dataclasses import AgentInput, Trajectory


DT = 0.5
TURN_RAD = np.deg2rad(15)


def turn_demand(path):
    """Return the net heading change and peak one-second mean of speed times yaw rate."""
    xy = np.vstack((np.zeros(2), path[:, :2]))
    yaw = np.unwrap(np.r_[0., path[:, 2]])
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / DT
    lateral = speed * np.abs(np.diff(yaw)) / DT
    return abs(yaw[-1]), float(np.max((lateral[1:] + lateral[:-1]) / 2))


def retime(path, limit):
    path = np.asarray(path)
    if path.shape != (8, 3) or not np.isfinite(path).all() or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a finite eight-pose WA-JEPA plan and a positive lateral acceleration limit")
    turn, peak = turn_demand(path)
    if turn < TURN_RAD or peak <= limit:
        return path
    # Progress follows the original curve. Start with the original clock rate,
    # approaching the curvature-limited speed ratio with a one-second time constant.
    ratio = np.sqrt(limit / peak)
    clock = DT * np.arange(9)
    t = clock[1:]
    sampled = t - (1 - ratio) * (t + np.expm1(-t))
    knots = np.vstack((np.zeros(3), path))
    knots[:, 2] = np.unwrap(knots[:, 2])
    out = np.column_stack([np.interp(sampled, clock, column) for column in knots.T])
    out[:, 2] = np.arctan2(np.sin(out[:, 2]), np.cos(out[:, 2]))
    return out.astype(path.dtype, copy=False)


class QinMengTurnAgent(WorldModelNavsimAgent):
    def __init__(self, calibration_path, **kwargs):
        super().__init__(**kwargs)
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        if calibration["schema"] != "navtrain-turn-demand-v1":
            raise ValueError("Unknown calibration format")
        self.turn_limit = float(calibration["limit_m_s2"])

    def name(self):
        return "qinmeng_wa_jepa_turn"

    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        initial = super().compute_trajectory(agent_input)
        return Trajectory(retime(initial.poses, self.turn_limit), initial.trajectory_sampling)
