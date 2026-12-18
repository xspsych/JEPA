"""Retrieve resolved motion episodes with causal actor, neighborhood and body descriptors."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class BehaviorQuery:
    """One row per target, expressed in its local longitudinal/lateral frame."""
    motion: np.ndarray
    environment: np.ndarray
    kind: np.ndarray
    size: np.ndarray
    personal: np.ndarray

    def keys(self, environment, group, personal):
        # Fixed physical scales avoid fitting any transform to the queried trip.
        parts = [self.motion / [3., 1.2, 2., 1.2, 5.]]
        if environment:
            road = self.environment[:, :5] / [1., 2., .35, 2., 2.]
            traffic = self.environment[:, 5:] / [25., 20., 4., 8., 25., 20., 4., 8.]
            parts.extend([road, traffic])
        if group:
            parts.extend([np.eye(3)[self.kind], self.size / [6., 2.5]])
        if personal:
            parts.append(self.personal / [15., .7, .4, .4, 2., .25])
        keys = np.concatenate(parts, axis=1)
        if not np.isfinite(keys).all():
            raise ValueError("Nonfinite memory key")
        return np.clip(keys, -6., 6.)


class EpisodeBank:
    """Only completed training episodes enter a frozen bank; actor IDs are used for deduplication."""

    def __init__(self, keys, actors, residuals, capacity=48):
        self.keys = np.asarray(keys, dtype=float)
        self.actors = np.asarray(actors)
        self.residuals = np.asarray(residuals, dtype=float)
        self.capacity = capacity
        if len(keys) != len(actors) or self.residuals.shape != (len(keys), 3, 2):
            raise ValueError("Every episode requires an actor and three displacement residuals")
        if not np.isfinite(self.residuals).all() or capacity < 1:
            raise ValueError("Invalid outcomes or capacity")
        unique, self.labels, counts = np.unique(self.actors, return_inverse=True, return_counts=True)
        if len(unique) < capacity:
            raise ValueError("Insufficient distinct actors for the retrieval budget")
        self.limit = min(len(keys), int(counts.max()) * capacity)
        self.tree = cKDTree(self.keys)

    def retrieve(self, queries):
        # cKDTree orders by distance. Keep the first occurrence of each target.
        ids = self.tree.query(queries, k=list(range(1, self.limit+1)), workers=2)[1]
        labels = self.labels[ids]
        order = np.argsort(labels, axis=1, kind="stable")
        sorted_ids = np.take_along_axis(labels, order, axis=1)
        duplicate = np.zeros_like(order, dtype=bool)
        duplicate[:, 1:] = sorted_ids[:, 1:] == sorted_ids[:, :-1]
        order[duplicate] = self.limit
        selected = np.sort(order, axis=1)[:, :self.capacity]
        if np.any(selected >= self.limit):
            raise ValueError("Could not retrieve distinct source objects")
        return np.take_along_axis(ids, selected, axis=1)

    def predict(self, queries, reference):
        ids = self.retrieve(queries)
        branches = reference[:, None] + self.residuals[ids]
        center = np.median(branches, axis=1)
        spread = np.quantile(np.abs(branches-center[:, None]), .90, axis=1)
        return center, np.maximum(spread, [.2, .15]), branches, ids


def approach_frequency(positions, ego_path, projected_half_extent):
    """Frequency of overlap at any sampled time with a fixed kinematic ego reference."""
    delta = np.abs(positions - ego_path[:, None])
    hits = (delta <= projected_half_extent[:, None, None, :] + .5).all(axis=-1)
    return hits.any(axis=-1).mean(axis=1)
