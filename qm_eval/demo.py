"""Generate toy geometry for interface tests. No dataset, metric labels or pretrained sensor models."""
import numpy as np
from qinmeng_worldmodel.failure_world import commands
from .packets import COMMON, OBS, forecast, prepare
from .runtime import predict, VERSIONS, ARMS, SIZES
from . import fields


def synthetic():
    rng = np.random.default_rng(721)
    n = 3
    d = {k: np.zeros((n, *shape), np.float32) for k, shape in (COMMON | OBS).items()}
    d["time"][:] = (-1.5, -1, -.5, 0)
    d["ego"][..., 0] = 7.
    d["ego"][..., 4] = d["time"] * 7.
    d["edge"] = d["edge"].astype(bool)
    for j in range(4):
        d["objects"][:, j, 0] = [13.+j, .4, .96, 3, 1, .49, .57, .22, .24, 1]
        d["objects"][:, j, 1] = [20., 3., .9, 8, 1, .61, .5, .12, .19, 1]
        d["color"][:, j, :2] = 1./24
    for key in ("context", "branch", "camera"):
        d[key][:] = rng.normal(0., .15, d[key].shape)
    t = np.arange(41, dtype=float)[None, :] / 10.
    lateral = np.r_[0., np.linspace(-3., 3., 24)][:, None]
    x = (7. + .25*lateral)*t
    y = lateral * (t/4.)**2
    yaw = np.arctan2(lateral*t/8., 7. + .25*lateral)
    d["paths"][:] = np.stack((x, y, yaw), -1)[:, 5::5]
    for j, (u, v) in enumerate(((4.049, 1.1485), (4.049, -1.1485), (-1.127, 1.1485), (-1.127, -1.1485))):
        d["xy"][:, :, :, j, 0] = x + u*np.cos(yaw) - v*np.sin(yaw)
        d["xy"][:, :, :, j, 1] = y + u*np.sin(yaw) + v*np.cos(yaw)
    d["first"] = commands(d["paths"])
    d["request"] = commands(d["paths"][:, ::4][:, :6])
    for k, width in (("B8", 3.3), ("C8", 3.5)):
        d[k][:] = width - abs(np.arange(112)*.5 - 24.)
    d["wa_risk"][:] = .01
    d["student"][:] = .015
    d["student"][:, 1, 0] = .25
    d["history_anchor"] = np.array([0, 3, 7], np.int64)
    d["xy"][2, -1, -1, 0, 0] = 60.  # one out-of-domain corner
    return d


def check():
    d = synthetic()
    # Test the signed distance networks independently of the simple analytic demo grids.
    projected = np.zeros((1, 33, 128, 112), dtype=np.float32)
    for view in ("B8", "C8"):
        sdf = fields.predict(projected, view)
        np.testing.assert_equal(sdf.shape, (1, 128, 112))
        np.testing.assert_array_less(np.abs(sdf), 8.0001)
    count = 0
    for version in VERSIONS:
        b = prepare(d, version)
        np.testing.assert_array_equal(b["complete"], [True, True, False])
        np.testing.assert_array_equal(b["anchor"][1:], [3, 7])
        for arm in ARMS:
            p = predict(b, version, arm)
            np.testing.assert_array_equal(p["action"][1:], [3, 7])
            np.testing.assert_array_equal(p["eligible"][:, 1], False)
            np.testing.assert_array_equal(p["eligible"][2], False)
            for k in ("probabilities", "road_risk", "utility"):
                np.testing.assert_array_equal(np.isfinite(p[k][:2]), True)
                np.testing.assert_array_equal(np.isnan(p[k][2]), True)
            offset = 0
            for size in SIZES:
                prob = p["probabilities"][:2, :, offset:offset+size]
                np.testing.assert_allclose(prob.sum(-1), 1., atol=1e-6)
                offset += size
            count += 1
    alt = {k: d[k] for k in COMMON} | forecast(d)
    loaded = prepare(alt, VERSIONS[-1])
    for k in b:
        np.testing.assert_array_equal(loaded[k], b[k])
    return dict(status="PASS", synthetic=True, windows=len(d["paths"]), configurations=count,
                complete=2, fallback=1, road_fields=2, devices=["cpu"], hard_score=None)
