"""Finite Gaussian scene-state transition, observation update and physical task readout."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


def camera_basis(scene):
    """An orthonormal involution; retain every camera, time, patch and channel."""
    a, b, c, d = scene
    return np.stack((a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d)) * .5


@dataclass
class State:
    scene: np.ndarray
    drive: np.ndarray

    def affine(self, other, scale):
        """self + scale * (other - self) in the registered basis."""
        view = (4,) + (1,) * (self.scene.ndim-1)
        return State(self.scene + scale[:4].reshape(view) * (other.scene-self.scene),
                     self.drive + scale[4:] * (other.drive-self.drive))

    def products(self, other):
        return np.r_[(self.scene * other.scene).mean(axis=(1, 2, 3, 4)), self.drive * other.drive]

    def diff(self, other):
        return State(self.scene-other.scene, self.drive-other.drive)

    def features(self):
        cams, times, height, width, channels = self.scene.shape
        tiles = self.scene.reshape(cams, times, 2, height//2, 2, width//2, channels)
        return np.r_[tiles.mean(axis=(1, 3, 5)).ravel(), self.drive]


def observe_file(path):
    with np.load(path) as f:
        return State(camera_basis(f["scene"].astype(float)), np.r_[f["history"].ravel(), f["dynamics"]].astype(float))


def contiguous(old, new):
    return (old is not None and old["log"] == new["log"] and old["index"]+1 == new["index"]
            and old["cmd"] == new["cmd"] and 400000 < new["timestamp"]-old["timestamp"] < 550000)


@dataclass
class GaussianModel:
    center: State
    decay: np.ndarray
    process: np.ndarray
    sensor: np.ndarray

    def predict(self, state, variance):
        return self.center.affine(state, self.decay), self.decay**2 * variance + self.process

    def update(self, state, variance, observation):
        predicted, prior_var = self.predict(state, variance)
        gain = prior_var / (prior_var + self.sensor)
        return predicted.affine(observation, gain), (1-gain) * prior_var

    def covariance(self, variance, i, j):
        first, second = sorted((i, j))
        marginal = self.decay**(2*first) * variance
        for t in range(first):
            marginal += self.decay**(2*t) * self.process
        return self.decay**(second-first) * marginal

    def sample_path(self, state, variance, steps, seed):
        """Draw one coherent whole-state path, including uncertainty at issue."""
        rng = np.random.default_rng(seed)
        for i in range(steps+1):
            if i:
                state, _ = self.predict(state, np.zeros_like(variance))
                variance = self.process
            std = np.sqrt(variance)
            state = State(state.scene + std[:4,None,None,None,None]*rng.standard_normal(state.scene.shape),
                          state.drive + std[4:]*rng.standard_normal(state.drive.shape))
            yield state


def fit_dynamics(records, load):
    center = load(records[0])
    for index, r in enumerate(records[1:], 2):
        observation = load(r)
        center.scene += (observation.scene-center.scene)/index
        center.drive += (observation.drive-center.drive)/index
    pairs = [(a, b) for a, b in zip(records, records[1:]) if contiguous(a, b)]
    if not pairs:
        raise ValueError("Training requires some contiguous same-command observations")
    xx, xy, yy = np.zeros((3, 4+len(center.drive)))
    for a, b in pairs:
        x, y = load(a).diff(center), load(b).diff(center)
        xx += x.products(x)
        xy += x.products(y)
        yy += y.products(y)
    decay = np.clip(xy / np.maximum(xx, 1e-12), 0., .999)
    residual = np.maximum((yy - 2*decay*xy + decay**2*xx)/len(pairs), 1e-8)
    # Process and sensor variance cannot be identified from a single innovation moment.
    # Fix the sensor share a priori and match the one-step observation residual.
    sensor = .1 * residual
    process = residual - (1+decay**2) * sensor
    return GaussianModel(center, decay, process, sensor), len(pairs)


def vehicle_events(frame):
    """Each event refers to the ego frame at the target, in metres."""
    ann = frame["anns"]
    boxes = np.asarray(ann["gt_boxes"])[np.asarray(ann["gt_names"]) == "vehicle"]
    if boxes.size == 0:
        return np.zeros(4)
    x, y = boxes[:, 0], boxes[:, 1]
    return np.array([np.any((x>2)&(x<30)&(abs(y)<3)), np.any((x< -2)&(x> -30)&(abs(y)<3)),
                     np.any((abs(x)<15)&(y>3)&(y<12)), np.any((abs(x)<15)&(y< -3)&(y> -12))], float)


@dataclass
class Occupancy:
    mean: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    norms: np.ndarray
    prevalence: np.ndarray

    def probability(self, features, variance):
        score = (features-self.mean) @ self.coef + self.intercept
        return ndtr(score / np.sqrt(.7**2 + variance @ self.norms))


def fit_occupancy(features, labels, scene_shape):
    x = np.stack(features)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), .01)
    x = (x-mean) / std
    labels = np.asarray(labels)
    response = 2*labels - 1
    intercept = response.mean(axis=0)
    gram = x @ x.T
    penalty = max(float(np.trace(gram)/len(x)), 1.)
    coef = (x.T @ np.linalg.solve(gram + penalty*np.eye(len(x)), response-intercept)) / std[:, None]
    cams, times, height, width, channels = scene_shape
    visual_count = cams * 2 * 2 * channels
    per_view = coef[:visual_count].reshape(cams, -1, len(intercept))
    norms = np.vstack([(per_view**2).sum(axis=1) / (times*height*width/4),
                       coef[visual_count:]**2])
    return Occupancy(mean, coef, intercept, norms, labels.mean(axis=0))
