"""Export-time controls (CONTROL-DESIGN.md §9 step 1): directions, invariants, novelty, preset blocks."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from training.amo import controls, wave_features as wf
from training.amo.corpus import prepare

try:
    from training.amo.native import _library_path

    _library_path(str(prepare.LIB) if prepare.LIB.is_file() else None)
    NATIVE = True
except (FileNotFoundError, OSError):
    NATIVE = False


class DirectionMath(unittest.TestCase):
    def test_constrained_meets_constraints_with_least_metric_norm(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((6, 6))
        G = A @ A.T + 0.1 * np.eye(6)
        rows = rng.standard_normal((3, 6))
        w = controls.constrained(G, rows, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(rows @ w, [1, 0, 0], atol=1e-9)
        # any other feasible move costs more: add a null-space step
        null = np.linalg.svd(rows)[2][3:]
        for v in null:
            other = w + 0.1 * v
            self.assertGreater(other @ G @ other, w @ G @ w)

    def test_invariant_rows_keep_only_audible_invariant_moves(self):
        C = np.array([[0.2, 0.0, 0.0], [0.0, 30.0, 0.0]])
        rows = controls.invariant_rows(C)
        self.assertEqual(rows.shape, (1, 3))
        np.testing.assert_allclose(np.abs(rows[0]), [0, 30, 0], atol=1e-9)

    def test_scale_respects_trust_radius_and_nearer_bound(self):
        self.assertAlmostEqual(controls.scale(np.array([1.0, 0.5]), np.array([1.0, 1.0])), controls.TRUST)
        self.assertAlmostEqual(controls.scale(np.array([1.0, 0.5]), np.array([0.1, 1.0])), 0.1)
        self.assertEqual(controls.scale(np.zeros(2), np.ones(2)), 0.0)


def tone(note, seconds=controls.SECONDS, bright=1.0):
    t = np.arange(int(seconds * controls.SR)) / controls.SR
    f = 440 * 2 ** ((note - 69) / 12)
    x = sum(np.sin(2 * np.pi * f * h * t) * bright ** h / h for h in range(1, 9) if f * h < controls.SR / 2)
    x = x * np.exp(-t / 0.4) * np.minimum(t / 0.005, 1)
    return np.stack([x, x], 1) * 0.2


class Novelty(unittest.TestCase):
    def chain(self, notes=(48, 72)):
        base = {}
        floor = {}
        for n in notes:
            audio = tone(n)
            base[(n, 0.7)] = {"audio": audio, "L": controls.log_bands(audio)}
            floor[(n, 0.7)] = controls.band_floor(audio)
        with mock.patch.object(controls, "SATURATION", (0.0,)), \
                mock.patch.object(controls, "REVERB", ((0.0, 0.0),)), \
                mock.patch.object(controls, "STRETCH", (1.0,)):
            return controls.EffectsChain(SimpleNamespace(base=base, floor=floor))

    def test_shared_eq_and_gain_envelope_is_not_novel(self):
        chain = self.chain()
        bands = np.arange(chain.raw0.shape[2])
        frames = np.arange(chain.raw0.shape[1])
        Y = chain.raw0 + 0.04 * (bands - 24)[None, None, :] + 0.5 * np.sin(frames / 9.0)[None, :, None]
        fit, base, _ = chain.fit(Y)
        self.assertGreater(base / controls.JND, 1)
        self.assertLess(fit / base, 0.1)

    def test_change_that_differs_by_note_is_novel(self):
        chain = self.chain()
        Y = chain.raw0.copy()
        Y[0] += 2.0 * (np.arange(Y.shape[2]) > 24)   # brighter only on the low note
        Y[1] -= 2.0 * (np.arange(Y.shape[2]) > 24)   # darker only on the high note
        fit, base, _ = chain.fit(Y)
        self.assertGreater(fit / base, 0.5)

    def test_gain_cannot_bring_back_silence(self):
        chain = self.chain()
        audible = chain.audibility(chain.raw0)
        self.assertGreaterEqual(audible.min(), 0.0)
        self.assertLessEqual(audible.max(), 1.0)
        self.assertAlmostEqual(chain.distance(chain.raw0, chain.raw0), 0.0)
        self.assertAlmostEqual(chain.distance(chain.raw0 + 0.2303, chain.raw0), 0.2303, delta=0.02)


class Measurements(unittest.TestCase):
    def test_pitch_and_loudness(self):
        audio = tone(60)
        self.assertAlmostEqual(controls.pitch_cents(audio, 60), 0.0, delta=3.0)
        detuned = tone(60.2)
        self.assertAlmostEqual(controls.pitch_cents(detuned, 60), 20.0, delta=4.0)
        self.assertAlmostEqual(controls.loudness_db(audio * 2) - controls.loudness_db(audio), 6.02, delta=0.01)
        self.assertIsNone(controls.pitch_cents(np.zeros_like(audio), 60))


@unittest.skipUnless(NATIVE, "native tensor library not built")
class EndToEnd(unittest.TestCase):
    def test_sine_fm_controls_and_preset_blocks(self):
        from training.amo.corpus import wav_to_preset
        from training.amo.native import NativeRuntime

        mono, *_ = prepare.make_document("sine_fm", np.random.default_rng(1).random(64))
        small = {"ANCHORS": (48, 72), "VELOCITIES": (0.7,), "SATURATION": (0.0, 3.0),
                 "REVERB": ((0.0, 0.0), (0.4, 0.4)), "STRETCH": (1.0,)}
        with mock.patch.multiple(controls, **small):
            block, matrix, report = controls.measure_controls(mono, "sine_fm", workers=1)
            space = controls.Space(mono, "sine_fm")
            self.assertEqual(space.document(z=np.zeros(space.K)), mono)  # knob 0 is the loaded sound
        self.assertEqual(block["schema"], controls.SCHEMA)
        self.assertEqual(block["anchors"], [48, 72])
        names = [c["name"] for c in report["bank_a"]]
        self.assertIn("FM depth into frequency", names)
        fm = next(c for c in report["bank_a"] if c["name"] == "FM depth into frequency")
        pan = next(c for c in report["bank_a"] if c["name"].startswith("pan"))
        self.assertGreater(fm["n_rel"], pan["n_rel"])   # FM depth is beyond EQ + gain; pan is not
        for bank in block["banks"].values():
            for control in bank:
                self.assertEqual(len(control["directions"]), 2)
                self.assertEqual(len(control["directions"][0]), len(block["coordinates"]))
        preset = wav_to_preset.make_preset(mono, "fm", voices=4)
        before = list(preset["tensors"]["parameters"]["values"])
        stored = preset["budget"]["stored_tensor_elements"]
        controls.attach(preset, mono, block, matrix, 4, len(mono["tensors"]["parameters"]["values"]))
        self.assertEqual(preset["tensors"]["parameters"]["values"], before)
        P = len(before)
        if "wave_features" in preset:
            wave = preset["wave_features"]
            self.assertEqual(wave["matrix"]["shape"], [P, 8])
            self.assertEqual(wave["descriptors"], list(wf.DESCRIPTORS))
            self.assertEqual(preset["budget"]["stored_tensor_elements"], stored + P * 8)
            # each knob alone at +-1 stays inside the bounds
            M = np.array(wave["matrix"]["values"]).reshape(P, 8)
            for k in range(8):
                for sign in (1, -1):
                    p = np.array(before) + sign * M[:, k]
                    for meta in preset["parameter_metadata"]:
                        self.assertGreaterEqual(p[meta["index"]], meta["min"] - 1e-9)
                        self.assertLessEqual(p[meta["index"]], meta["max"] + 1e-9)
        self.assertTrue(all(0 <= m["index"] < P for m in preset["parameter_metadata"]))
        with NativeRuntime(preset, 48000.0, prepare.LIB):
            pass


if __name__ == "__main__":
    unittest.main()
