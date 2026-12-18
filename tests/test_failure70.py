"""Check the causal input boundary, branch construction, loss masks and finite policy."""
from unittest import TestCase

import numpy as np
import torch
from qinmeng_worldmodel import failure_world as fw
from tests._failure70 import forecast, weights


class FailureWorldTests(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(71)
        self.net = fw.World().eval()
        self.context = torch.randn(2, 215)
        self.first = torch.randn(2, 25, 4, 6)
        self.branch = torch.randn(2, 25, 565)
        self.request = torch.randn(2, 6, 4, 6)

    def reach(self):
        return self.net.reach(self.context, self.first, self.branch)

    def test_causal_rollout(self):
        end, now, aux = self.reach()
        tail = self.net.extend(end, self.request)
        self.assertEqual(aux.shape, (2, 25, 4, 8))
        self.assertEqual(tail.shape, (2, 25, 6, 8))
        self.first[0, 3, 2] += 4.
        self.branch[0, 3] *= -1
        next_end, next_now, next_aux = self.reach()
        torch.testing.assert_close(aux[:, :, :2], next_aux[:, :, :2])
        self.assertGreater((aux-next_aux).abs().max().item(), 0)
        for a, b in ((end, next_end), (now, next_now), (tail, self.net.extend(next_end, self.request))):
            torch.testing.assert_close(a[1], b[1])
            torch.testing.assert_close(a[0, :3], b[0, :3])
            torch.testing.assert_close(a[0, 4:], b[0, 4:])

    def test_branch_and_action_permutations(self):
        end, now, aux = self.reach()
        idx = torch.randperm(25)
        a, b, c = self.net.reach(self.context, self.first[:, idx], self.branch[:, idx])
        for x, y in ((a, end), (b, now), (c, aux)):
            torch.testing.assert_close(x, y[:, idx])
        tail = self.net.extend(end, self.request)
        order = torch.randperm(6)
        torch.testing.assert_close(self.net.extend(a, self.request[:, order]), tail[:, idx][:, :, order])

    def test_later_control_and_backward_path(self):
        end, _, _ = self.reach()
        base = self.net.extend(end, self.request)
        self.request[:, 5] += 2.
        new = self.net.extend(end, self.request)
        torch.testing.assert_close(base[:, :, :5], new[:, :, :5])
        self.assertGreater((base-new).abs().max().item(), 0)
        new[:, :, 5, 0].sum().backward()
        for layer in (self.net.first, self.net.second):
            self.assertGreater(layer.weight_ih.grad.abs().sum().item(), 0)

    def test_no_labels_in_forecast(self):
        with self.assertRaises(ValueError):
            forecast({}, dict(context=self.context, first=self.first, x=self.branch,
                              action=self.request, failure=torch.ones(2)))
        with self.assertRaises(ValueError):
            self.net.extend(self.reach()[0], self.request[:, :5])
        with self.assertRaises(ValueError):
            fw.commands(np.zeros((2, 7, 3)))

    def test_drive_mass_and_missing_banks(self):
        d = np.array(["X", "X", "Y", "Y"])
        data = dict(failure=torch.tensor([True, False, True, False]),
                    original=torch.tensor([False, False, True, False]),
                    valid=torch.tensor([[1, 1], [0, 1], [1, 1], [0, 0]], dtype=torch.bool))
        current, w = weights(data, d, "cf")
        torch.testing.assert_close(current, torch.tensor([1.25, .75, 1.25, .75]))
        torch.testing.assert_close(w.sum(1), torch.tensor([1.25, .75, 2., 0.]))
        torch.testing.assert_close(w[0], torch.tensor([.625, .625]))
        unif, _ = weights(data, d, "uniform")
        torch.testing.assert_close(unif, torch.ones(4))
        _, sparse = weights(data, d, "sparse")
        torch.testing.assert_close(sparse, torch.tensor([[0., 0.], [0., 1.5], [2.5, 0.], [0., 0.]]))
        self.assertTrue(data["valid"][0].all())

    def test_unobserved_labels_are_ignored(self):
        data = dict(context=self.context, first=self.first, x=self.branch, now=torch.rand(2, 25, 8),
                    state=torch.rand(2, 25, 4, 8), mask=torch.zeros(2, 25, 4, 8, dtype=torch.bool),
                    labels=torch.rand(2, 2, 25, 6, 8), requests=torch.randn(2, 2, 6, 4, 6))
        data["mask"][:, :, :, 0] = True
        w = (torch.ones(2), torch.tensor([[1., 0.], [0., 0.]]))
        idx = torch.arange(2)
        original = fw.loss(self.net, data, idx, w, "cf")
        data["labels"][w[1] == 0] = float("nan")
        data["state"][~data["mask"]] = 100.
        same = fw.loss(self.net, data, idx, w, "cf")
        torch.testing.assert_close(original, same)
        same.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters()))

    def test_counterfactual_backups(self):
        gen = np.random.default_rng(9)
        q = gen.random((4, 25))
        f = gen.random((4, 25, 6))
        for m, expected in (("cf", f), ("now", np.ones_like(f)),
                            ("shuffle", np.roll(f, 7, axis=1)),
                            ("shared", f.mean(1, keepdims=True))):
            np.testing.assert_allclose(fw.backup(q, f, m), q[:, :, None]*expected)
        f[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fw.backup(q, f, "cf")

    def test_finite_selector(self):
        paths = np.zeros((2, 25, 8, 3))
        paths[0, 7, :, 0] = 1.
        joint = np.zeros((2, 25, 6))
        joint[0, 7, 5] = .9
        joint[0, 8, :] = 1.
        risk = np.zeros((2, 25, 4))
        risk[:, 0] = .8
        risk[0, 7] = .05
        risk[0, 8, 2] = np.nextafter(.05, 1.)
        proposal = fw.propose(paths, joint, risk)
        np.testing.assert_array_equal(proposal.action, [7, 0])
        np.testing.assert_allclose(proposal.margin, [.89, 0])
        np.testing.assert_array_equal(proposal.select(proposal.margin[0]), [0, 0])
        np.testing.assert_array_equal(proposal.select(.88), [7, 0])
        risk[0, 7, 0] = np.nan
        with self.assertRaises(ValueError):
            fw.propose(paths, joint, risk)
