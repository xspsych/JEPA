"""Synthetic checks for the road-risk and immediate-value ablations. No sensor files."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from qinmeng_worldmodel import road_transition as rt, trajectory_value as tv


class RoadPolicyTests(TestCase):
    def setUp(self):
        self.paths = np.zeros((1, 25, 8, 3))
        self.paths[0, 1, :, 0] = 2.
        wa, student = np.zeros((2, 1, 25, 4))
        over = np.nextafter(.05, 1.)
        wa[0, 1, 1] = .9                  # Only this veto should be lifted.
        student[0, 2, 1] = over
        for j, axis in enumerate((0, 2, 3)):
            wa[0, 4+j, axis] = over
            student[0, 7+j, axis] = over
        wa[0, 10] = student[0, 10] = .05
        student[0, 11, 1] = .04
        self.road = np.zeros((1, 25))
        self.road[0, [3, 10, 11]] = [over, .05, .03]
        now = np.full((1, 25), .2)
        now[0, 1:10] = 1.
        now[0, 1] = .9
        future = np.full((1, 25, 6), .25)
        future[:, :, 5] = 1.
        future[0, 12, 5] = .1
        future[0, 12, 2] = .8
        self.values = np.zeros_like(now)
        self.values[0, 12] = 1.
        self.base = dict(wa=wa, student=student, risk=np.maximum(wa, student),
                         now=now, future=future, joint=now[..., None]*future)
        self.ref = rt.cf.propose(self.paths, self.base["joint"], self.base["risk"])

    def test_risk_replaces_only_wa_road_and_retains_all_other_vetoes(self):
        frozen = {k: v.copy() for k, v in self.base.items()}
        revised_wa = self.base["wa"].copy()
        revised_wa[:, :, 1] = self.road
        expected = np.maximum(revised_wa, self.base["student"])
        for mode in ("risk", "both"):
            with self.subTest(mode=mode), patch.object(rt.cf, "propose", wraps=rt.cf.propose) as propose:
                p = rt.revised(mode, self.paths, self.base, self.road, self.values)
                np.testing.assert_array_equal(propose.call_args.args[2], expected)
                np.testing.assert_array_equal(np.flatnonzero(~p.eligible[0]), np.arange(2, 10))
                self.assertTrue(p.eligible[0, 10])  # Exactly .05 passes.
                if mode == "risk":
                    np.testing.assert_array_equal(p.utility, self.ref.utility)
                    np.testing.assert_array_equal(p.action, [1])
        for key in frozen:
            np.testing.assert_array_equal(self.base[key], frozen[key])

    def test_value_keeps_gate_cost_and_action_specific_successors(self):
        v = rt.revised("value", self.paths, self.base, self.road, self.values)
        both = rt.revised("both", self.paths, self.base, self.road, self.values)
        risk = rt.revised("risk", self.paths, self.base, self.road, self.values)
        np.testing.assert_array_equal(v.eligible, self.ref.eligible)
        np.testing.assert_array_equal(both.eligible, risk.eligible)
        np.testing.assert_array_equal(both.utility, v.utility)
        # Reference .1, candidate 1 pays .02 shape cost, candidate 12 backs up successor 2.
        np.testing.assert_allclose(v.utility[0, [0, 1, 3, 12]], [0., .45-.02-.1, .5-.1, .6*.8-.1])
        np.testing.assert_array_equal(v.action, [3])
        np.testing.assert_array_equal(both.action, [12])

    def test_anchors_and_missing_geometry_revert_whole_windows(self):
        joint = np.zeros((4, 25, 6))
        joint[:, 7, 0] = .5
        prop = rt.cf.propose(np.zeros((4, 25, 8, 3)), joint, np.zeros((4, 25, 4)))
        valid = np.ones((4, 25), dtype=bool)
        valid[2:, 24] = False  # Even an unchosen trajectory invalidates this comparison.
        complete = valid.all(1)
        anchor = np.array([0, 6, 0, 13])
        np.testing.assert_array_equal(rt.anchored(prop, .49, anchor, complete), [7, 6, 0, 13])
        np.testing.assert_array_equal(rt.anchored(prop, .5, anchor, complete), anchor)
        for a, ok in ((anchor.astype(float), complete), (anchor + 25, complete),
                      (anchor, valid), (anchor, complete.astype(int))):
            with self.assertRaises(ValueError):
                rt.anchored(prop, .1, a, ok)

    def test_calibration_cut_blocks_hard_loss_and_immediate_loss_including_ties(self):
        joint = np.zeros((5, 25, 6))
        joint[:, 2, 0] = [.1, .3, .3, .4, .5]
        p = rt.cf.propose(np.zeros((5, 25, 8, 3)), joint, np.zeros((5, 25, 4)))
        h, q = np.ones((5, 25, 4)), np.ones((5, 25))
        self.assertEqual(tv.calibrate(p, h, q), .02)
        h[0, 2, 3] = 0.
        self.assertEqual(tv.calibrate(p, h, q), .1)
        q[1, 2], q[4, 2] = .94, .95
        cut = tv.calibrate(p, h, q)
        self.assertEqual(cut, .3)
        np.testing.assert_array_equal(rt.anchored(p, cut, np.zeros(5, int), np.ones(5, bool)),
                                      [0, 0, 0, 2, 2])

    def test_invalid_mode_and_forecasts(self):
        for mode, r, q in (("other", 0., 0.), ("value", 0., np.nan), ("risk", -.1, 0.),
                           ("both", 1.1, 0.), ("value", 0., 1.1)):
            with self.assertRaises(ValueError):
                rt.revised(mode, self.paths, self.base, np.full_like(self.road, r),
                           np.full_like(self.values, q))


class RoadFeatureTests(TestCase):
    def test_future_exposure_and_permutation(self):
        d = np.ones((1, 25, 41, 4))
        paths = np.zeros((1, 25, 8, 3))
        d[0, 3, 0, 0] = -1.
        d[0, 4, 17, 3] = -.1  # Between the half-second samples.
        d[0, 4, 40, 1] = .1
        paths[0, 4, -1, 0] = 2.
        x = rt.describe(d, paths)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x[0, 3, 22:26], 0.)
        np.testing.assert_allclose(x[0, 4, 14:18], [1., -.1, 1., .1])
        np.testing.assert_allclose(x[0, 4, 22:26], [1/40, 2/40, .4/40, .3])
        idx = np.arange(24, -1, -1)
        np.testing.assert_array_equal(rt.describe(d[:, idx], paths[:, idx]), x[:, idx])
        d[0, 18, 24, 2] = np.nan
        with self.assertRaises(ValueError):
            rt.describe(d, paths)

    def test_forward_reverse_features_targets_and_equal_drive_weight(self):
        x = np.arange(75.).reshape(3, 25, 1)
        q = x[..., 0]/75.
        road = np.ones((3, 25))
        road[0, 2] = 0.
        road[1, 0] = 0.
        with patch("sklearn.ensemble.ExtraTreesRegressor") as forest:
            rt.fit(x, road, q, np.array(["a", "a", "b"]))
        self.assertEqual([c.kwargs["random_state"] for c in forest.call_args_list], [731, 732])
        self.assertEqual(forest.return_value.fit.call_count, 2)
        for call in forest.return_value.fit.call_args_list:
            xp, y = call.args
            self.assertEqual(xp.shape, (144, 3))
            np.testing.assert_array_equal(xp[[1, 24, 71]], [[0, 2, 2], [25, 26, 1], [50, 74, 24]])
            np.testing.assert_array_equal(xp[72:, :2], xp[:72, [1, 0]])
            np.testing.assert_array_equal(xp[72:, 2], -xp[:72, 2])
            np.testing.assert_array_equal(y[[1, 24, 71], :2], [[1, 0], [0, 1], [0, 0]])
            np.testing.assert_allclose(y[24], [0, 1, 25/75, 26/75])
            np.testing.assert_array_equal(y[72:], y[:72, [1, 0, 3, 2]])
            w = call.kwargs["sample_weight"].reshape(2, 3, 24)
            self.assertTrue((w > 0).all())
            np.testing.assert_array_equal(w[0], w[1])
            np.testing.assert_allclose(w[:, :2].sum(1), w[:, 2])

    def test_inference_uses_forward_pairs_and_averages_reference_per_window(self):
        x = np.arange(50.).reshape(2, 25, 1)
        a = np.arange(48.)/100
        scores = np.column_stack((a, .5-a, a, .1+a))
        models = [Mock(), Mock()]
        for model, shift in zip(models, (0., .2)):
            model.predict.return_value = scores + shift
        loss, repair, values = rt.infer(models, x)
        for model in models:
            model.predict.assert_called_once()
            np.testing.assert_array_equal(model.predict.call_args.args[0], rt.pairs(x))
        a = a.reshape(2, 24)
        np.testing.assert_array_equal(loss[:, 0], 0.)
        np.testing.assert_array_equal(repair[:, 0], 0.)
        np.testing.assert_allclose(loss[:, 1:], a+.1)
        np.testing.assert_allclose(repair[:, 1:], .6-a)
        np.testing.assert_allclose(values[:, 0], a.mean(1)+.1)
        np.testing.assert_allclose(values[:, 1:], a+.2)

    def test_isotonic_calibration_clips_extremes_and_excludes_reference(self):
        raw = np.r_[.1, np.repeat([.1, .4, .7, .9], 6)][None, :]
        road = np.ones_like(raw)
        for i, failures in enumerate((1, 5, 2, 6)):
            road[0, 1+i*6:1+i*6+failures] = 0.
        curve = rt.calibrator(raw, road)
        probe = np.array([[.9, 0., .1, .4, .55, .7, 1.]])
        np.testing.assert_allclose(rt.calibrate_probability(probe, curve),
                                   [[0., 1/6, 1/6, 7/12, 7/12, 7/12, 1.]])
        # A failing reference can be repaired, but never incurs *new* road loss.
        road[0, 0] = 0.
        np.testing.assert_array_equal(rt.calibrate_probability(probe, rt.calibrator(raw, road)), 0.)
