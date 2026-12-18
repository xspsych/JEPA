"""Causal choices from frozen actor-contact predictions on WA-JEPA paths."""
from pathlib import Path

import numpy as np


def yield_path(path, speed):
    """Slow the reference clock by an equivalent 2 m/s² while following its curve."""
    path = np.asarray(path, dtype=float)
    if path.shape != (8, 3) or not np.isfinite(path).all() or not np.isfinite(speed) or speed < 0:
        raise ValueError("Expected a finite eight-pose path and nonnegative speed")
    if speed < 1:
        return path.copy()
    times = np.arange(9) * 0.5
    q = np.minimum(times[1:], speed / 2)
    slowed = q - q*q/speed
    knots = np.vstack([np.zeros(3), path])
    knots[:, 2] = np.unwrap(knots[:, 2])
    result = np.column_stack([np.interp(slowed, times, column) for column in knots.T])
    result[:, 2] = np.arctan2(np.sin(result[:, 2]), np.cos(result[:, 2]))
    return result


def choose(paths, baseline_index, hits, yield_hits):
    """Return native-only and optional yield indices; an empty time grid is invalid."""
    curves = np.asarray(paths, dtype=float)
    if curves.shape != (4, 8, 3) or not np.isfinite(curves).all() or baseline_index not in range(4):
        raise ValueError("Expected four candidate paths and a valid baseline index")
    if len(hits) != 4 or any(len(grid) != 8 for grid in hits) or len(yield_hits) != 8:
        raise ValueError("Expected eight signed contact bins per path")
    if not any(hits[baseline_index]):
        return baseline_index, baseline_index
    clear = [idx for idx, grid in enumerate(hits) if not any(grid)]
    if clear:
        mse = ((curves[:, :, :2] - curves[baseline_index, :, :2])**2).sum(axis=2).mean(axis=1)
        winner = min(clear, key=lambda idx: (mse[idx], idx))
        return winner, winner
    return baseline_index, baseline_index if any(yield_hits) else 4


def issue():
    from panel import OUT
    from early_signal_data import digest, read_json, save

    dest = OUT / "actor-native-v1"
    source = dest / "forecasts.json"
    rows = []
    for entry in read_json(source)["rows"]:
        row = {key: entry[key] for key in ("group", "log", "drive", "i", "token", "t")}
        base = entry["baseline_index"]
        indices = {"baseline": base}
        for mode in ("current", "accel3"):
            indices[mode], indices[mode + "_yield"] = choose(
                entry["paths"], base, entry["hits"][mode], entry["yield_hits"][mode])
        rows.append(dict(row, indices=indices))
    save(dest / "decisions.json", {"forecast_sha256": digest(source), "protocol": digest(dest / "PROTOCOL.md"),
                                  "selector": digest(Path(__file__)), "rows": rows})
    print(f"Signed choices for {len(rows)} entries")


if __name__ == "__main__":
    issue()
