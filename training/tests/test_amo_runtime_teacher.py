import unittest

import numpy as np

from training.amo import runtime_dataset as rd
from training.amo import runtime_teacher as rt
from training.amo import wave_features as wf


class AnalyticSpace:
    """Descriptors are a smooth nonlinear function of u, so paths need re-linearisation."""

    def __init__(self, K=4, seed=0):
        rng = np.random.default_rng(seed)
        self.K = K
        self.A = rng.standard_normal((8, K))
        self.A[7] = 0.0                      # one knob with no effect: must stay inactive
        self.u0 = np.zeros(K)
        self.calibration = wf.Calibration.fit(rng.standard_normal((400, 8)) * 2.0)

    def u_bounds(self):
        return np.full(self.K, -3.0), np.full(self.K, 3.0)

    def values(self, u):
        return self.A @ u + 0.1 * np.tanh(u).sum()

    def measure(self, u, pitch):
        valid = np.ones(8, dtype=bool)
        valid[7] = False
        return self.values(np.asarray(u, float)), valid

    def jacobian(self, u, pitch):
        u = np.asarray(u, float)
        Jd = self.A + 0.1 * (1 - np.tanh(u) ** 2)[None, :]
        Jd[7] = 0.0
        U, S, _ = np.linalg.svd(np.eye(self.K))
        return Jd, U, np.ones(self.K), np.full(self.K, 0.1), np.ones(self.K, dtype=bool)


class TeacherTest(unittest.TestCase):
    def test_single_knob_path_reaches_target_percentile(self):
        space = AnalyticSpace()
        d0, _ = space.measure(space.u0, 60)
        p0 = space.calibration.percentile(d0)
        fractions, points, reached = rt.knob_path(space, 60, 0, 1, max_steps=40, d0=d0)
        self.assertGreater(reached, 0.97)
        self.assertTrue(np.all(np.diff(fractions) > 0))
        p = space.calibration.percentile(space.values(points[-1]))
        self.assertAlmostEqual(p[0], min(p0[0] + rt.GAIN, 1.0), delta=0.03)

    def test_inactive_knob_keeps_the_sound(self):
        space = AnalyticSpace()
        table = rt.knob_paths(space, 60, max_steps=4)
        fractions, points, reached = table["paths"][(7, 1)]
        self.assertEqual(reached, 0.0)
        np.testing.assert_array_equal(rt.path_point(table["paths"][(7, 1)], 1.0), space.u0)

    def test_zero_knobs_return_the_authored_sound_exactly(self):
        space = AnalyticSpace()
        table = rt.knob_paths(space, 60, max_steps=4)
        u, residual, weight = rt.teacher_point(space, table, np.zeros(8), space.jacobian(space.u0, 60))
        np.testing.assert_array_equal(u, space.u0)
        self.assertEqual(weight, 1.0)

    def test_gauss_newton_reduces_combined_error(self):
        space = AnalyticSpace()
        table = rt.knob_paths(space, 60, max_steps=40)
        c = np.array([0.8, -0.6, 0.5, 0, 0, 0, 0, 0])
        composed = rt.compose(table, space.u0, c)
        _, before, _ = rt.gauss_newton(space, composed, 60, c, table, space.jacobian(space.u0, 60))
        u, residual, _ = rt.teacher_point(space, table, c, space.jacobian(composed, 60), correct=True)
        self.assertLess(np.abs(residual).max(), np.abs(before).max())

    def test_small_knob_turns_make_small_moves(self):
        space = AnalyticSpace()
        table = rt.knob_paths(space, 60, max_steps=40)
        low, high = space.u_bounds()
        for k in range(7):
            for sign in (1, -1):
                u = rt.path_point(table["paths"][(k, sign)], 0.05)
                self.assertLess(np.max(np.abs(u - space.u0) / (high - low)), 0.1)

    def test_bounds_are_respected(self):
        space = AnalyticSpace()
        space.u_bounds = lambda: (np.full(space.K, -0.05), np.full(space.K, 0.05))
        fractions, points, reached = rt.knob_path(space, 60, 1, -1, max_steps=8)
        self.assertTrue(np.all(np.abs(points) <= 0.05 + 1e-12))
        self.assertLess(reached, 1.0)


class DatasetTest(unittest.TestCase):
    def test_sequences_hold_pool_entries_and_interpolate_pitch(self):
        rng = np.random.default_rng(1)
        c = rt.sample_knobs(rng, 32)
        lattice = np.array([36.0, 60.0, 84.0])
        u = np.stack([np.full((32, 2), q) for q in lattice])        # u* equals the pitch
        pool = {"c": c, "u": u, "weight": np.ones((3, 32)), "lattice": lattice}
        wave, midi, targets, weights = rd.build_sequences(
            rng, pool, count=6, events=40, voices=8, period_seconds=128 / 48000, reads_midi=True,
            target_of=lambda v: v)
        self.assertEqual(wave.shape, (6, 40, 8))
        self.assertEqual(midi.shape, (6, 40, 80))
        gated = midi[..., 2::10] > 0
        keys = midi[..., 9::10]
        for n in range(6):
            for t in range(40):
                if gated[n, t].any():
                    expected = np.clip(keys[n, t][gated[n, t]].mean(), 36, 84)
                    self.assertAlmostEqual(targets[n, t, 0], expected, places=2)
        for n in range(6):
            for t in range(40):
                self.assertTrue(np.any(np.all(np.isclose(c, wave[n, t]), axis=1)))

    def test_midi_mask_reads_velocity_gate_and_key_only(self):
        mask = rd.midi_input_mask(2)
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 2, 9, 11, 12, 19])


class FoldTest(unittest.TestCase):
    def test_folded_model_matches_normalised_model(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        from training.amo.contracts import TensorSchema
        from training.amo.runtime_model import RuntimeTensorModel
        from training.amo import runtime_train
        widths = {k: 0 for k in ("audio", "midi", "gesture", "user_preference", "latent", "context", "wave_feature")}
        widths["midi"], widths["wave_feature"] = 4, 8
        torch.manual_seed(0)
        model = RuntimeTensorModel(widths, 6, {"parameters": TensorSchema(("parameter",), (5,))})
        x = torch.randn(3, 7, 12) * 50 + 10
        mean, scale = torch.randn(12), torch.rand(12) + 0.5
        mask = torch.ones(12)
        mask[1] = 0
        out_mean, out_scale = torch.randn(5), torch.rand(5) + 0.1
        with torch.no_grad():
            expected, _ = runtime_train._unroll(model, (x - mean) / scale * mask)
            expected = expected * out_scale + out_mean
        runtime_train.fold(model, mean * mask, scale, mask, out_mean, out_scale)
        with torch.no_grad():
            actual, _ = runtime_train._unroll(model, x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
