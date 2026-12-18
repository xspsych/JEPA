"""Gaussian scene filter with the last observed innovation as an auxiliary state."""
from dataclasses import dataclass

import numpy as np

try:
    from .scene_state import State, contiguous
except ImportError:  # Standalone experiment entry.
    from scene_state import State, contiguous


def add_scaled(value, increment, scale):
    return State(value.scene + scale[:4, None, None, None, None] * increment.scene,
                 value.drive + scale[4:] * increment.drive)


@dataclass
class Belief:
    mean: State
    innovation: State
    variance: np.ndarray


@dataclass
class InnovationFilter:
    base: object
    feedback: np.ndarray

    def start(self, measurement):
        zero = State(np.zeros_like(measurement.scene), np.zeros_like(measurement.drive))
        return Belief(measurement, zero, self.base.sensor.copy())

    def forecast_mean(self, belief, steps):
        if steps < 1:
            raise ValueError("A forecast requires a positive step count")
        a = self.base.decay
        mean = self.base.center.affine(belief.mean, a**steps)
        return add_scaled(mean, belief.innovation, a**(steps-1) * self.feedback)

    def observe(self, belief, measurement):
        forecast = self.forecast_mean(belief, 1)
        prior = self.base.decay**2 * belief.variance + self.base.process
        gain = prior / (prior + self.base.sensor)
        return Belief(forecast.affine(measurement, gain), measurement.diff(forecast), (1-gain)*prior)

    def joint(self, variance, horizon):
        """Affine laws for [X, posterior mean, last innovation] and measured Y.

        In each coordinate block all times share independent standard normals for
        the initial filtering error and the subsequent process and sensor shocks.
        Rows of the returned loading matrices therefore specify cross-time covariance.
        Both X and posterior means are relative to the frozen training center.
        """
        a, q, r, b = self.base.decay, self.base.process, self.base.sensor, self.feedback
        groups = len(a)
        means = np.zeros((horizon+1, groups, 3, 2))
        noise = np.zeros((horizon+1, groups, 3, 1+2*horizon))
        observed = np.zeros((horizon,groups,1+2*horizon))
        means[0, :, 0, 0] = means[0, :, 1, 0] = means[0, :, 2, 1] = 1.
        noise[0,:,0,0] = np.sqrt(variance)
        for step in range(1,horizon+1):
            prior = a*a*variance + q
            gain = prior / (prior+r)
            variance = (1-gain)*prior
            transition = np.zeros((groups,3,3))
            transition[:,0,0], transition[:,0,2] = a, b
            transition[:,1,0], transition[:,1,1], transition[:,1,2] = gain*a, (1-gain)*a, b
            transition[:,2,0], transition[:,2,1] = a, -a
            means[step] = transition @ means[step-1]
            noise[step] = transition @ noise[step-1]
            noise[step,:,0,2*step-1] = np.sqrt(q)
            noise[step,:,1,2*step-1], noise[step,:,1,2*step] = gain*np.sqrt(q), gain*np.sqrt(r)
            noise[step,:,2,2*step-1], noise[step,:,2,2*step] = np.sqrt(q), np.sqrt(r)
            observed[step-1] = noise[step,:,1] + (1-gain[:,None])*noise[step,:,2]
        return means, noise, observed


def fit_feedback(base, train, load):
    """One added coefficient per existing block, fitted only to matured training triples."""
    zero = InnovationFilter(base, np.zeros_like(base.decay))
    xx = np.zeros_like(base.decay)
    xy = np.zeros_like(base.decay)
    triples = []
    previous = None
    for row in train:
        obs = load(row)
        if contiguous(previous, row):
            if length >= 2:
                target_error = obs.diff(zero.forecast_mean(belief, 1))
                xx += belief.innovation.products(belief.innovation)
                xy += belief.innovation.products(target_error)
                triples.append(row["token"])
            belief = zero.observe(belief, obs)
            length += 1
        else:
            belief, length = zero.start(obs), 1
        previous = row
    if not triples:
        raise ValueError("No mature within-command training triples")
    return InnovationFilter(base, xy/(xx+np.maximum(.01*xx,1e-9))), triples
