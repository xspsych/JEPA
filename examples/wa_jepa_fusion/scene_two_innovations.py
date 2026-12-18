"""Closed Gaussian dynamics with two successive, fully observed innovations."""
from dataclasses import dataclass

import numpy as np

if __package__:
    from .scene_innovation import Belief, InnovationFilter, add_scaled
    from .scene_state import State
else:
    from scene_innovation import Belief, InnovationFilter, add_scaled
    from scene_state import State


@dataclass
class TwoLagBelief(Belief):
    previous: State


@dataclass
class TwoLagFilter(InnovationFilter):
    second: np.ndarray

    def start(self, measurement):
        root = super().start(measurement)
        return TwoLagBelief(root.mean, root.innovation, root.variance, root.innovation)

    def observe(self, belief, measurement):
        updated = super().observe(belief, measurement)
        return TwoLagBelief(updated.mean, updated.innovation, updated.variance, belief.innovation)

    def forecast_mean(self, belief, steps):
        if steps < 1:
            raise ValueError("Expected a future time step")
        a = self.base.decay
        mean = self.base.center.affine(belief.mean, a**steps)
        recent = a**(steps-1)*self.feedback
        if steps >= 2:
            recent = recent + a**(steps-2)*self.second
        return add_scaled(add_scaled(mean, belief.innovation, recent),
                          belief.previous, a**(steps-1)*self.second)

    def joint(self, variance, horizon):
        """Affine coefficients and Gaussian noise loadings for X, m, e[t], e[t-1]."""
        a, q, r = self.base.decay, self.base.process, self.base.sensor
        groups = len(a)
        means = np.zeros((horizon+1, groups, 4, 3))
        shocks = np.zeros((horizon+1, groups, 4, 1+2*horizon))
        sensor = np.zeros((horizon, groups, 1+2*horizon))
        means[0, :, 0, 0] = means[0, :, 1, 0] = 1
        means[0, :, 2, 1] = means[0, :, 3, 2] = 1
        shocks[0,:,0,0] = np.sqrt(variance)
        dynamics = np.zeros((groups,4,4))
        dynamics[:,0,0] = a
        dynamics[:,2,0], dynamics[:,2,1], dynamics[:,3,2] = a, -a, 1
        dynamics[:,0,2] = dynamics[:,1,2] = self.feedback
        dynamics[:,0,3] = dynamics[:,1,3] = self.second
        for step in range(1,horizon+1):
            prior = a*a*variance + q
            gain = prior/(prior+r)
            variance = (1-gain)*prior
            dynamics[:,1,0], dynamics[:,1,1] = gain*a, (1-gain)*a
            means[step] = dynamics @ means[step-1]
            shocks[step] = dynamics @ shocks[step-1]
            w, v = 2*step-1, 2*step
            shocks[step,:,0,w] = shocks[step,:,2,w] = np.sqrt(q)
            shocks[step,:,1,w], shocks[step,:,1,v] = gain*np.sqrt(q), gain*np.sqrt(r)
            shocks[step,:,2,v] = np.sqrt(r)
            sensor[step-1] = shocks[step,:,0]
            sensor[step-1,:,v] += np.sqrt(r)
        return means, shocks, sensor
