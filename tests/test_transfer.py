"""Boundary tests for the portable packet interface."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from qm_eval.demo import synthetic
from qm_eval.packets import forecast, prepare, validate, COMMON, roads
from qm_eval.runtime import predict


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cf_or_frozen(self):
        d = synthetic()
        b = prepare(d)
        other = prepare({k: d[k] for k in COMMON} | forecast(d))
        for k in b:
            np.testing.assert_array_equal(b[k], other[k])

    def test_unknown_field_and_invalid_values(self):
        d = synthetic()
        for k, v in [("label", d["paths"]), ("history_anchor", np.array([0., 1., 2.])),
                     ("wa_risk", np.full_like(d["wa_risk"], 1.1)),
                     ("camera", np.full_like(d["camera"], np.nan)), ("objects", d["objects"][:, :2])]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate(d | {k: v})

    def test_geometry_limits(self):
        d = synthetic()
        d["xy"][0, 0, 0, 0] = [59.5, 31.5]
        d["xy"][1, 0, 0, 0] = [-4., -24.]
        r = roads(d)
        np.testing.assert_array_equal(r["complete"], [True, True, False])
        self.assertEqual(r["B8"][0, 0, 0], d["B8"][0, -1, -1])
        self.assertEqual(r["C8"][1, 0, 0], d["C8"][1, 0, 0])

    def test_all_incomplete(self):
        d = synthetic()
        d["xy"][:, 24, 40, 3, 1] = 31.51
        b = prepare(d)
        r = predict(b)
        np.testing.assert_array_equal(r["action"], b["anchor"])
        self.assertFalse(r["eligible"].any())
        self.assertTrue(np.isnan(r["probabilities"]).all())

    def test_out_of_order(self):
        d = synthetic()
        d["time"][0, 1] = d["time"][0, 0]
        with self.assertRaises(ValueError):
            prepare(d)

    def test_order_alignment(self):
        batch = prepare(synthetic())
        batch["action"][:, :2] = batch["action"][:, [1, 0]]
        with self.assertRaises(ValueError):
            predict(batch)

    def test_no_objects(self):
        d = synthetic()
        d["objects"].fill(0.)
        d["color"].fill(0.)
        b = prepare(d)
        self.assertTrue(np.isfinite(predict(b)["utility"][:2]).all())

    @patch("qm_eval.runtime.rt.calibrate_probability", side_effect=lambda raw, curve: np.zeros_like(raw))
    def test_only_nonzero_feasible_switch(self, zero_road):
        # Isolate the student gate by holding the competing road estimate fixed at zero.
        b = prepare(synthetic())
        b["anchor"][:] = [0, 3, 7]
        b["now"].fill(0.)
        b["future"].fill(0.)
        b["now"][:, 2] = 1.
        b["future"][:, 2] = 1.
        b["student"][:, 3:] = 1.
        r = predict(b)
        zero_road.assert_called_once()
        self.assertTrue(r["eligible"][0, 2])
        np.testing.assert_array_equal(r["action"], [2, 3, 7])
        b["student"][:, 2, 1] = .051
        np.testing.assert_array_equal(predict(b)["action"], [0, 3, 7])
