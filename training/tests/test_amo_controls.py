"""Export-time controls (CONTROL-DESIGN.md §9 step 1): directions, invariants, novelty, preset blocks."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from training.amo import complexity, controls, wave_features as wf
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
                mock.patch.object(controls, "LAYERS", ("none",)), \
                mock.patch.object(controls, "HOLD", (False,)), \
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

    def test_narrow_resonance_and_filter_envelope_are_not_novel(self):
        chain = self.chain()
        bands, frames = np.arange(chain.raw0.shape[2]), np.arange(chain.raw0.shape[1])
        resonance = 1.5 * np.exp(-0.5 * ((bands - 26) / 1.5) ** 2)
        closing = np.exp(-frames / 20.0)[:, None] * 0.05 * (bands - 24)[None, :]
        for change in (resonance[None, None, :], closing[None]):
            fit, base, _ = chain.fit(chain.raw0 + change)
            self.assertLess(fit / base, 0.15)

    def test_fit_residual_norm_is_the_distance_and_never_worse_than_no_effects(self):
        chain = self.chain()
        Y = chain.raw0 + np.random.default_rng(0).normal(0, 1, chain.raw0.shape)
        fit, base, _, residual = chain.fit(Y, full=True)
        self.assertLessEqual(fit, base)
        self.assertAlmostEqual(float(np.linalg.norm(residual)), fit, places=5)

    def test_sustain_loop_imitates_a_longer_release(self):
        base, floor = {}, {}
        t = np.arange(int(controls.SECONDS * controls.SR)) / controls.SR
        target = []
        for n in (48, 72):
            x = np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t) * 0.3
            late = np.maximum(t - controls.NOTE_OFF, 0)
            audio = np.stack([x * np.exp(-late / 0.01)] * 2, 1)
            base[(n, 0.7)] = {"audio": audio, "L": controls.log_bands(audio)}
            floor[(n, 0.7)] = controls.band_floor(audio)
            target.append(controls.log_bands(np.stack([x * np.exp(-late / 0.2)] * 2, 1)))
        chain = controls.EffectsChain(SimpleNamespace(base=base, floor=floor))
        fit, before, setting = chain.fit(np.stack(target))
        self.assertTrue(setting["hold"])
        self.assertLess(fit / before, 0.2)

    def test_gain_cannot_bring_back_silence(self):
        chain = self.chain()
        audible = chain.audibility(chain.raw0)
        self.assertGreaterEqual(audible.min(), 0.0)
        self.assertLessEqual(audible.max(), 1.0)
        self.assertAlmostEqual(chain.distance(chain.raw0, chain.raw0), 0.0)
        self.assertAlmostEqual(chain.distance(chain.raw0 + 0.2303, chain.raw0), 0.2303, delta=0.02)


class Selection(unittest.TestCase):
    @staticmethod
    def candidate(name, residual):
        r = np.concatenate([residual, np.zeros(len(residual))]).astype(np.float32)   # knob ends -1 | +1
        return {"name": name, "renders": True, "invariant": True, "n_rel": 0.9,
                "n_abs": float(np.linalg.norm(r)), "residual": r}

    def test_bank_a_skips_what_chosen_knobs_already_combine_to(self):
        x = self.candidate("x", [9, 0, 0])
        y = self.candidate("y", [0, 8, 0])
        both = self.candidate("x and y", [5, 5, 0.5])    # 0.7 cosine to each, but inside their span
        z = self.candidate("z", [0, 0, 4])
        chosen = controls.select_a([both, z, y, x])
        self.assertEqual([c["name"] for c in chosen], ["x", "y", "z"])
        self.assertEqual(both["rejected"], ["chosen controls already cover it"])

    def test_bank_a_reversed_knob_is_the_same_control(self):
        x, back, other = (self.candidate(n, r) for n, r in (("x", [9, 0]), ("back", [8, 0]), ("y", [0, 5])))
        back["residual"] = np.roll(back["residual"], 2)
        self.assertEqual([c["name"] for c in controls.select_a([back, x, other])], ["x", "y"])
        self.assertEqual(back["rejected"], ["chosen controls already cover it"])

    def test_bank_a_limit_and_thresholds(self):
        many = [self.candidate(str(i), np.eye(10)[i] * (4 + i)) for i in range(10)]
        many[9]["n_rel"] = 0.1
        chosen = controls.select_a(many)
        self.assertEqual([c["name"] for c in chosen], list("87654321"))
        self.assertEqual(many[0]["rejected"], ["bank full"])

    def test_bank_c_prefers_specific_and_inimitable_rise(self):
        def cand(rise, n_rel):
            rise = np.array(rise, float)
            return {"kind": 0, "rise": rise, "curve": np.outer([0, 0.5, 1], rise), "effect": 5.0, "n_rel": n_rel}
        easy, novel = cand([1.0, 0, 0, 0], 0.1), cand([0.8, 0, 0, 0], 0.7)
        vague = cand([1.0, 1.5, 0, 0], 0.9)
        chosen = controls.select_rising(controls.TIMBRE, [easy, novel, vague])
        self.assertEqual(len(chosen), 1)
        self.assertIs(chosen[0], novel)
        self.assertIn("another kind of timbre saturation moves further", vague["rejected"])

    def test_bank_d_gives_every_kind_its_own_characteristic_move(self):
        def cand(kind, rise, z):
            rise = np.array(rise, float)
            return {"kind": kind, "rise": rise, "curve": np.outer([0, 0.5, 1], rise), "effect": 5.0, "n_rel": 0.5,
                    "z": {60: np.array(z, float)}}
        moves = {"slow": ([0, 3, 1, 1, 0.5], [1, 0, 0]), "fast": ([0, 1, 1, 1, 4], [0, 1, 0]),
                 "both": ([0, 4, 3, 2, 5], [1, 1, 0])}
        chosen = controls.select_rising(controls.COMPLEXITY, [
            cand(k, rise, z) for k in range(1, 5) for rise, z in moves.values()])
        picked = {c["kind"]: c["z"][60].tolist() for c in chosen}
        self.assertEqual(picked[1], [1, 0, 0])
        self.assertEqual(picked[4], [0, 1, 0])
        self.assertEqual(len({tuple(z) for z in picked.values()}), len(picked))   # never the same move twice

    def test_one_sided_scale_uses_only_the_bound_ahead(self):
        bounds = np.array([[-0.01, 0.5], [-0.5, 0.01]])
        self.assertAlmostEqual(controls.one_sided_scale(np.array([1.0, -1.0]), bounds), 0.5)
        self.assertAlmostEqual(controls.one_sided_scale(np.array([-1.0, 0.0]), bounds), 0.01)
        self.assertEqual(controls.one_sided_scale(np.zeros(2), bounds), 0.0)


class TimbreSaturation(unittest.TestCase):
    def sound(self, ratios, note=57, decay=None, tremolo=0.0):
        t = np.arange(int(controls.SECONDS * controls.SR)) / controls.SR
        f = 440 * 2 ** ((note - 69) / 12)
        x = sum(np.sin(2 * np.pi * f * r * t) * (np.exp(-t * i / decay) if decay else 1.0)
                for i, r in enumerate(ratios)) / len(ratios)
        x = x * (1 + tremolo * np.sin(2 * np.pi * 25 * t)) * 0.3 * (t < controls.NOTE_OFF)
        return np.stack([x, x], 1)

    def test_each_kind_rises_with_its_own_cause(self):
        base = controls.timbre_saturation(self.sound([1, 2, 3]), 57)
        k = {name: i for i, name in enumerate(controls.TIMBRE_SATURATION)}
        self.assertGreater(controls.timbre_saturation(self.sound([1, 2, 3, 5, 7, 9]), 57)[k["density"]],
                           base[k["density"]] + 0.5)
        self.assertGreater(controls.timbre_saturation(self.sound([1, 2.3, 3.4]), 57)[k["inharmonicity"]],
                           base[k["inharmonicity"]] + 0.2)
        self.assertGreater(controls.timbre_saturation(self.sound([1, 2, 3], decay=0.1), 57)[k["evolution"]],
                           base[k["evolution"]] + 0.03)
        self.assertGreater(controls.timbre_saturation(self.sound([1, 2, 3], tremolo=0.6), 57)[k["texture"]],
                           base[k["texture"]] + 0.2)

    def test_level_does_not_count(self):
        audio = self.sound([1, 2.3, 3], decay=0.2)
        np.testing.assert_allclose(controls.timbre_saturation(audio * 0.1, 57),
                                   controls.timbre_saturation(audio, 57), rtol=1e-6)
        self.assertTrue(np.isfinite(controls.timbre_saturation(np.zeros_like(audio), 57)).all())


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
                 "REVERB": ((0.0, 0.0), (0.4, 0.4)), "STRETCH": (1.0,), "LAYERS": ("none", "chorus")}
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
        self.assertGreaterEqual(len(block["banks"]["C"]), 1)
        for control in block["banks"]["C"]:             # one-sided, rising, inside the bounds
            self.assertEqual(control["range"], [0, 1])
            row = next(r for r in report["bank_c"] if r["name"] == control["name"] and not r["rejected"])
            own = [step[controls.TIMBRE_SATURATION.index(control["name"])] for step in row["curve"]]
            self.assertTrue(all(b > a for a, b in zip(own, own[1:])))
            for direction in control["directions"]:
                for delta, c in zip(direction, space.coords):
                    end = (math.log(c["value"]) if c["log"] else c["value"]) + delta
                    end = math.exp(end) if c["log"] else end
                    if delta:
                        self.assertGreaterEqual(end, c["min"] - 1e-4 * (c["max"] - c["min"]))
                        self.assertLessEqual(end, c["max"] + 1e-4 * (c["max"] - c["min"]))
        self.assertEqual(set(block["complexity"]), {"schema", "held_seconds", *complexity.KINDS})
        self.assertLessEqual(len(block["banks"]["D"]), len(complexity.KINDS))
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
