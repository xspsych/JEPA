"""In-memory tests for causal track updates and independent footprint queries."""
import unittest

import numpy as np

from qinmeng_worldmodel import scene_memory as sm


def detection(x, y=0., score=.9, kind=3, camera=1, u=.5):
    return [x, y, score, kind, camera, u, .4, .2, .1, 1.]


def frame(*rows):
    packet = np.zeros((16, 10))
    packet[:len(rows)] = np.asarray(rows).reshape(-1, 10)
    return packet


def step(previous, timestamp, *rows, scene=(.1, .4), origin=(0., 0.)):
    return sm.update(previous, frame(*rows), timestamp, scene, origin)


def footprint(n=1):
    # Native FL, FR, RL, RR order. Non-square so a swapped axis changes the gap.
    box = np.array([[2., 1.], [2., -1.], [-2., 1.], [-2., -1.]])
    return np.broadcast_to(box, (n, 25, 4, 4, 2)).copy()


class UpdateTests(unittest.TestCase):
    def test_increasing_finite_timestamps_and_fixed_scene_width(self):
        old = step(None, -.5, detection(7.))
        for bad in (-.5, -.6, np.inf, -np.inf, np.nan):
            with self.subTest(stamp=bad), self.assertRaises(ValueError):
                step(old, bad)
        with self.assertRaises(ValueError):
            step(old, 0., scene=(1.,))
        with self.assertRaises(ValueError):
            step(old, 0., scene=(1., np.nan))
        with self.assertRaises(ValueError):
            step(old, 0., origin=(np.nan, 0.))
        with self.assertRaises(ValueError):
            sm.update(None, np.zeros((4, 16, 10)), 0., np.zeros(2))
        invalid = frame(detection(5.))
        invalid[0, 9] = .3
        with self.assertRaises(ValueError):
            sm.update(None, invalid, 0., np.zeros(2))

    def test_missed_frame_projects_once_and_decays_until_expiry(self):
        first = step(None, -1.5, detection(4.))
        moving = step(first, -1., detection(5.))
        self.assertAlmostEqual(moving.tracks[0, sm.VX], 1.4)
        missing = step(moving, -.5, scene=(1., 2.))
        row = missing.tracks[0]
        self.assertAlmostEqual(row[0], 5.7)
        self.assertAlmostEqual(row[2], .9 * np.exp(-.5 / .6))
        self.assertAlmostEqual(row[sm.MISSED], .5)
        self.assertEqual(row[sm.HITS], 2)
        self.assertEqual(row[sm.SPAN], .5)
        decay = np.exp(-.5 / .8)
        np.testing.assert_allclose(missing.ema, decay * moving.ema + (1. - decay) * np.array([1., 2.]))
        expired = step(missing, 0.)
        self.assertFalse(expired.tracks.any())

    def test_recovery_uses_elapsed_time_since_measurement(self):
        first = step(None, -1.5, detection(4.))
        moving = step(first, -1., detection(5.))
        lost = step(moving, -.5)
        recovered = step(lost, 0., detection(7., score=.8))
        row = recovered.tracks[0]
        # Predicted x=6.4 and innovation=.6. Last measurement was one second ago.
        self.assertAlmostEqual(row[sm.VX], 1.4 + .38 * .6 / 1.)
        self.assertAlmostEqual(row[sm.SPAN], 1.5)
        self.assertAlmostEqual(row[sm.RESID], .5 * .5 + .5 * .6)
        self.assertEqual(row[sm.MISSED], 0.)
        self.assertEqual(row[sm.HITS], 3.)
        self.assertEqual(row[2], .8)
        self.assertFalse(recovered.tracks[1:].any())

    def test_one_second_gap_resets_tracks_and_scene(self):
        first = step(None, -1.5, detection(6.))
        old = step(first, -1., detection(7.))
        for dt in (1., 1.000504):
            with self.subTest(dt=dt):
                new = step(old, -1. + dt, detection(8.), scene=(2., -4.))
                fresh = step(None, -1. + dt, detection(8.), scene=(2., -4.))
                np.testing.assert_array_equal(new.tracks, fresh.tracks)
                np.testing.assert_array_equal(new.ema, fresh.ema)
        self.assertFalse(step(old, 0.).tracks.any())

    def test_changed_detection_slots_do_not_transfer_another_actors_history(self):
        first = step(None, -.5, detection(10., score=.95), detection(-7., score=.6))
        incoming = frame(detection(11., score=.6), detection(-8., score=.95))
        # A masked row has high confidence. It must not participate in matching.
        incoming[8, :9] = detection(12., score=1.)[:9]
        a = sm.update(first, incoming, 0., (.3, .4))
        b = sm.update(first, incoming[::-1], 0., (.3, .4))
        np.testing.assert_array_equal(a.tracks, b.tracks)
        np.testing.assert_array_equal(a.tracks[:2, 0], [-8., 11.])
        np.testing.assert_allclose(a.tracks[:2, sm.VX], [-1.4, 1.4])
        np.testing.assert_array_equal(a.tracks[:2, sm.HITS], [2., 2.])
        self.assertFalse(a.tracks[2:].any())

    def test_matching_is_one_to_one_in_both_directions(self):
        old = step(None, -.5, detection(9.))
        # Two nearby same-camera detections may compete for a single previous observation.
        split = step(old, 0., detection(10., score=.99), detection(9.2, score=.6))
        np.testing.assert_array_equal(split.tracks[:2, sm.HITS], [1., 2.])
        self.assertAlmostEqual(split.tracks[1, sm.VX], .28)
        two = step(None, -.5, detection(9.), detection(11.))
        merged = step(two, 0., detection(9.2))
        np.testing.assert_array_equal(merged.tracks[:2, sm.HITS], [2., 1.])
        np.testing.assert_array_equal(merged.tracks[:2, sm.MISSED], [0., .5])
        self.assertFalse(merged.tracks[2:].any())

    def test_cross_view_duplicate_suppression_and_capacity(self):
        near = step(None, -.5, detection(7., camera=2, score=.5), detection(7.2, camera=1))
        self.assertEqual(near.tracks[0, 4], 1.)
        self.assertFalse(near.tracks[1:].any())
        full = step(near, 0., *(detection(-20. - j) for j in range(16)))
        self.assertEqual(full.tracks.shape, (16, 16))
        self.assertTrue((full.tracks[:, 9] == 1.).all())
        self.assertTrue((full.tracks[:, sm.MISSED] == 0.).all())
        self.assertTrue((full.tracks[:, 0] <= -20.).all())

    def test_prefix_is_immutable_and_independent_of_later_observations(self):
        packets = np.stack([frame(detection(3.)), frame(detection(4.)), frame(detection(5.))])
        scenes = np.array([[1., 2.], [3., 4.], [5., 6.]])
        first = sm.update(None, packets[0], -1., scenes[0])
        prefix = sm.update(first, packets[1], -.5, scenes[1])
        saved = prefix.tracks.copy(), prefix.ema.copy()
        forecast = sm.query(prefix.tracks[None], footprint())
        a = sm.update(prefix, packets[2], 0., scenes[2])
        packets[:] = 0.
        scenes[:] = -100.
        b = sm.update(prefix, packets[2], 0., scenes[2])
        self.assertFalse(np.array_equal(a.tracks, b.tracks))
        self.assertFalse(np.array_equal(a.ema, b.ema))
        np.testing.assert_array_equal(prefix.tracks, saved[0])
        np.testing.assert_array_equal(prefix.ema, saved[1])
        np.testing.assert_array_equal(sm.query(prefix.tracks[None], footprint()), forecast)
        np.testing.assert_array_equal(first.ema, [1., 2.])
        self.assertEqual(first.tracks[0, 0], 3.)


class QueryTests(unittest.TestCase):
    def test_native_corner_order_velocity_and_four_horizons(self):
        track = step(None, 0., detection(6., 2.)).tracks
        track[0, sm.VX] = 1.
        out = sm.query(track[None], footprint())
        self.assertEqual(out.shape, (1, 25, 56))
        self.assertEqual(out.dtype, np.float32)
        a = out.reshape(1, 25, 4, 14)[0, 0]
        t = np.arange(1., 5.)
        # Rectangle spans [-2,2] by [-1,1]. Circle center is (6+t,2).
        gap = np.hypot(4. + t, 1.) - 1.45
        np.testing.assert_allclose(a[:, 0], gap, atol=1.e-6)
        np.testing.assert_allclose(a[:, 1], gap - .47*t, atol=1.e-6)
        np.testing.assert_allclose(a[:, 2], np.hypot(6., 2.))
        np.testing.assert_array_equal(a[:, 3], 6. + t)
        np.testing.assert_array_equal(a[:, 4], gap < 5.)
        np.testing.assert_array_equal(a[:, 5], 6. + t)
        np.testing.assert_array_equal(a[:, 6], [2.] * 4)
        np.testing.assert_array_equal(a[:, 8], [1.] * 4)
        np.testing.assert_allclose(a[:, 13], .47*t)

    def test_rigid_translation_and_rotation_preserve_longitudinal_and_lateral(self):
        tracks = step(None, 0., detection(8., -2., kind=8)).tracks[None]
        tracks[0, 0, sm.VX:sm.VY+1] = [1., .25]
        corners = footprint()
        expected = sm.query(tracks, corners)
        rot = np.array([[0., 1.], [-1., 0.]])
        shift = [12., -30.]
        tracks[0, 0, :2] = tracks[0, 0, :2] @ rot + shift
        tracks[0, 0, sm.VX:sm.VY+1] = tracks[0, 0, sm.VX:sm.VY+1] @ rot
        np.testing.assert_allclose(sm.query(tracks, corners @ rot + shift), expected, atol=1.e-6)

    def test_empty_rows_use_sentinels_and_masked_contents_are_irrelevant(self):
        tracks = np.stack([step(None, 0.).tracks, step(None, 0., detection(3.)).tracks])
        boxes = footprint(2)
        expected = sm.query(tracks, boxes)
        empty = expected[0].reshape(25, 4, 14)
        self.assertTrue((empty[:, :, :4] == 65.).all())
        self.assertFalse(empty[:, :, 4:].any())
        self.assertFalse(np.array_equal(expected[0], expected[1]))
        masked = tracks[:, :, 9] == 0.
        tracks[masked] = 123.
        tracks[..., 9][masked] = 0.
        np.testing.assert_array_equal(sm.query(tracks, boxes), expected)
        np.testing.assert_array_equal(sm.query(tracks[:, ::-1], boxes), expected)

    def test_independent_candidates_windows_and_earlier_query_ticks(self):
        tracks = np.stack([step(None, 0., detection(3.)).tracks, step(None, 0., detection(12.)).tracks])
        corners = footprint(2)
        corners[:, :, :, :, 0] += np.arange(25)[None, :, None, None] / 3.
        old = sm.query(tracks, corners)
        perm = np.random.default_rng(19).permutation(25)
        np.testing.assert_array_equal(sm.query(tracks, corners[:, perm]), old[:, perm])
        changed = corners.copy()
        changed[0, 7, -1] += [10., 20.]
        new = sm.query(tracks, changed)
        self.assertFalse(np.array_equal(old[0, 7, -14:], new[0, 7, -14:]))
        np.testing.assert_array_equal(old[0, 7, :-14], new[0, 7, :-14])
        np.testing.assert_array_equal(np.delete(old, 7, axis=1), np.delete(new, 7, axis=1))
        np.testing.assert_array_equal(new[1], old[1])

    def test_degenerate_missing_or_nonfinite_query_inputs(self):
        tracks = step(None, 0.).tracks[None]
        boxes = footprint()
        with self.assertRaises(ValueError):
            sm.query(tracks, boxes[:, :-1])
        with self.assertRaises(ValueError):
            sm.query(tracks, boxes[:, :, :, :3])
        invalid = boxes.copy()
        invalid[:, :, :, 1] = invalid[:, :, :, 0]
        with self.assertRaises(ValueError):
            sm.query(tracks, invalid)
        boxes[0, 2, 1, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            sm.query(tracks, boxes)


if __name__ == "__main__":
    unittest.main()
