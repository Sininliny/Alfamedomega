"""Pitch normalisation: analysing a moved note and mapping back reproduces the original."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

from training.amo.corpus import pitchnorm, prepare, resynth, resynth_wav

try:
    from training.amo.native import _library_path

    _library_path(str(prepare.LIB) if prepare.LIB.is_file() else None)
    NATIVE = True
except (FileNotFoundError, OSError):
    NATIVE = False

SR = 24000


def performance(note, frames, note_off=0.5, sr=SR):
    return {"version": "amo.performance-plan/2", "sample_rate": sr, "frames": frames, "midi_note": note,
            "tuning_cents": 0.0, "velocity": 0.7, "note_off_seconds": note_off, "events": "held",
            "vibrato_rate": 5.0, "vibrato_cents": 17.0, "input_seed": 1, "input_kind": "none", "role": "instrument"}


class ShiftTests(unittest.TestCase):
    def test_trained_notes_match_the_corpus_registers(self):
        self.assertEqual(pitchnorm.TRAINED_NOTES[:5], [34, 35, 36, 37, 38])
        self.assertEqual(pitchnorm.TRAINED_NOTES[-3:], [67, 68, 69])
        self.assertNotIn(42, pitchnorm.TRAINED_NOTES)

    def test_nearest_moves_lows_up_highs_down_and_keeps_trained_notes(self):
        self.assertEqual(pitchnorm.choose_shift(24), 10)       # C1 -> 34
        self.assertEqual(pitchnorm.choose_shift(96), -27)      # C7 -> 69
        self.assertEqual(pitchnorm.choose_shift(47), 0)
        self.assertEqual(pitchnorm.choose_shift(41), -3)       # gap 39..44: nearer cluster below
        self.assertEqual(pitchnorm.choose_shift(42), 3)

    def test_modes(self):
        self.assertEqual(pitchnorm.choose_shift(80, "off"), 0)
        self.assertEqual(pitchnorm.choose_shift(80, "fixed:58"), -22)
        self.assertEqual(pitchnorm.choose_shift(30, "47"), 17)
        with self.assertRaises(ValueError):
            pitchnorm.parse_mode("octave")


class MappingTests(unittest.TestCase):
    def test_round_trip_is_identity_for_every_instrument_family(self):
        rng = np.random.default_rng(1)
        for name in prepare.NAMES[:24]:
            doc, *_ = prepare.make_document(name, rng.random(64))
            for f in (0.37, 2.0, 5.3):
                there, report = pitchnorm.scale_construction(doc, f)
                if report["clamped"]:  # an allpass corner pushed past Nyquist cannot come back
                    continue
                back, _ = pitchnorm.scale_construction(there, 1 / f)
                for tensor in ("parameters", "routing", "modulation"):
                    np.testing.assert_allclose(back["tensors"][tensor]["values"], doc["tensors"][tensor]["values"],
                                               rtol=1e-6, atol=1e-9, err_msg=f"{name} {tensor} f={f}")

    def test_units(self):
        doc, *_ = prepare.make_document("saw_lowpass", np.full(64, 0.5))
        out, _ = pitchnorm.scale_construction(doc, 2.0)
        p, q = doc["tensors"]["parameters"]["values"], out["tensors"]["parameters"]["values"]
        self.assertAlmostEqual(q[1], p[1] / 2)                 # ADSR attack seconds
        cutoff = next(i["parameters"]["offset"] for i in doc["instances"] if i["primitive"].startswith("filter."))
        self.assertAlmostEqual(q[cutoff], p[cutoff] * 2)       # cutoff Hz
        self.assertAlmostEqual(q[cutoff + 1], p[cutoff + 1])   # Q
        # Note-frequency ratios (midi element 0 -> Hz) are dimensionless and stay.
        ratio = [pr for pr in doc["projections"] if pr["source"] == "midi" and pr["source_element"] == 0][0]
        k = ratio["weight_element"]
        self.assertEqual(out["tensors"]["routing"]["values"][k], doc["tensors"]["routing"]["values"][k])

    def test_allpass_coefficient_moves_its_corner(self):
        for c in (-0.6, 0.0, 0.5):
            moved = pitchnorm._scale_value(c, pitchnorm.ALLPASS, 0.5)
            w = 2 * np.arctan((1 + c) / (1 - c))
            self.assertAlmostEqual(2 * np.arctan((1 + moved) / (1 - moved)), w * 0.5, places=6)

    def test_unknown_primitive_is_refused(self):
        doc, *_ = prepare.make_document("saw_lowpass", np.full(64, 0.5))
        doc["instances"][0]["primitive"] = "mystery.op"
        with self.assertRaises(ValueError):
            pitchnorm.scale_construction(doc, 2.0)

    def test_hz_clamp_and_ring_growth(self):
        doc, *_ = prepare.make_document("saw_comb", np.full(64, 0.9))
        out, report = pitchnorm.scale_construction(doc, 0.2, max_hz=1000.0)
        ring = next(i for i in out["instances"] if i["primitive"] == "time.ring_allpass.v1")
        delay = out["tensors"]["parameters"]["values"][ring["parameters"]["offset"]]
        self.assertGreater(delay, 256)
        self.assertGreaterEqual(ring["state_size"] - 2 - 1, delay)
        self.assertEqual(len(ring["initial_state"]), ring["state_size"])
        self.assertTrue(report["grown_rings"])


class AudioTests(unittest.TestCase):
    def test_varispeed_moves_a_sine_by_the_shift(self):
        rate = 48000
        t = np.arange(rate * 2) / rate
        x = np.column_stack([np.sin(2 * np.pi * 220 * t)] * 2)
        for shift in (-7.0, 5.5, 12.0):
            y = pitchnorm.varispeed(x, rate, shift, SR)
            self.assertAlmostEqual(len(y) / SR, 2 / 2 ** (shift / 12), places=2)
            estimate = resynth_wav.estimate_pitch(y, SR)
            self.assertAlmostEqual(estimate, 57 + shift, delta=0.05)

    def test_resample_removes_content_above_the_new_nyquist(self):
        rate = 48000
        t = np.arange(rate) / rate
        x = np.column_stack([np.sin(2 * np.pi * 15000 * t)] * 2)
        y = pitchnorm.resample(x, rate, SR)
        self.assertLess(np.sqrt(np.mean(y[2000:-2000] ** 2)), 1e-3)

    def test_estimate_pitch_reads_high_notes(self):
        rate = 48000
        t = np.arange(rate) / rate
        for note in (84, 90, 96):
            f = 440 * 2 ** ((note - 69) / 12)
            x = sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, 6) if k * f < rate / 2)
            self.assertAlmostEqual(resynth_wav.estimate_pitch(np.column_stack([x, x]), rate), note, delta=0.1)


@unittest.skipUnless(NATIVE, "alfa_tensor_c is not built")
class EquivarianceTests(unittest.TestCase):
    """Phi_r(C) at note n + s renders varispeed(render(C at n), s)."""

    def check(self, name, note, target, limit):
        doc, *_ = prepare.make_document(name, np.random.default_rng(7).random(64))
        shift = target - note
        r = 2 ** (shift / 12)
        x = resynth.render(doc, performance(note, int(2.4 * r * SR) + 2000))
        y = pitchnorm.varispeed(x, SR, shift, SR)
        mapped, _ = pitchnorm.scale_construction(doc, r)
        z = resynth.render(mapped, performance(target, len(y), 0.5 / r))
        u = resynth.render(doc, performance(target, len(y), 0.5 / r))
        if r < 1:  # the slowed render is empty above r * Nyquist; compare below it
            def band(a):
                return pitchnorm.resample(pitchnorm.resample(a, SR, SR * r), SR * r, SR)[:len(a)]
            y, z, u = band(y), band(z), band(u)
        length = int(2.0 * SR)
        target_spectra = resynth.log_spectra(y[:length])
        mapped_distance = resynth.distance(resynth.log_spectra(z[:length]), target_spectra)
        unmapped_distance = resynth.distance(resynth.log_spectra(u[:length]), target_spectra)
        self.assertLess(mapped_distance, limit, name)
        self.assertLess(mapped_distance, unmapped_distance / 2, name)

    def test_low_notes_moved_up(self):
        for name in ("additive_dense12", "impulse_modal12", "sine_fm", "additive_resonator"):
            self.check(name, 28, 36, 0.1)
        self.check("saw_lowpass", 28, 36, 0.25)  # polyBLEP aliasing does not scale with pitch

    def test_high_notes_moved_down(self):
        for name in ("additive_dense12", "impulse_modal4", "fm_lowpass", "impulse_waveguide"):
            self.check(name, 74, 58, 0.15)


class OracleEncoder:
    """Stands in for the torch encoder: answers Phi_r(C) for the note it is told."""

    typical_log_rms = np.log(0.1)

    def __init__(self, name, doc, true_note):
        self.type_id = prepare.NAMES.index(name)
        self.doc, self.true_note = doc, true_note
        self.heard_note = None

    def guess(self, x, conditions, exclude=()):
        self.heard_note = int(round(float(conditions[4]) * 127))
        moved, _ = pitchnorm.scale_construction(self.doc, 2 ** ((self.heard_note - self.true_note) / 12))
        values = {name: list(moved["tensors"][name]["values"]) for name in ("parameters", "routing", "modulation")}
        values["assets"] = [v for node in moved["instances"] for a in node["assets"] for v in a["values"]]
        probabilities = np.zeros(len(prepare.NAMES))
        probabilities[self.type_id] = 1
        return self.type_id, values, probabilities


@unittest.skipUnless(NATIVE, "alfa_tensor_c is not built")
class GuessWavTests(unittest.TestCase):
    def test_a_high_note_is_heard_in_the_trained_register_and_mapped_back(self):
        name, note = "additive_sparse4", 81
        doc, *_ = prepare.make_document(name, np.full(64, 0.5))
        audio = resynth.render(doc, performance(note, 48000 * 3, 0.6, sr=48000))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "high.wav"
            prepare.write_wav(path, audio * (0.5 / np.abs(audio).max()), 48000)
            encoder = OracleEncoder(name, doc, note)
            result = resynth_wav.guess_wav(encoder, path)
        with tempfile.TemporaryDirectory() as folder:  # the same file analysed where it is
            path = Path(folder) / "high.wav"
            prepare.write_wav(path, audio * (0.5 / np.abs(audio).max()), 48000)
            plain = resynth_wav.guess_wav(OracleEncoder(name, doc, note), path, normalize="off")
        info = result["info"]["pitch_normalization"]
        self.assertEqual(encoder.heard_note, 69)
        self.assertEqual(info["analysis_note"], 69)
        self.assertAlmostEqual(info["shift_semitones"], -12, delta=0.1)
        # Same preview quality as hearing it at 81 (the oracle is exact either way).
        self.assertLess(result["info"]["spectral_distance"], plain["info"]["spectral_distance"] + 0.05)
        np.testing.assert_allclose(result["construction"]["tensors"]["parameters"]["values"],
                                   doc["tensors"]["parameters"]["values"], rtol=0.02, atol=1e-6)

    def test_off_keeps_the_old_behaviour(self):
        name, note = "additive_sparse4", 81
        doc, *_ = prepare.make_document(name, np.full(64, 0.5))
        audio = resynth.render(doc, performance(note, 48000 * 3, 0.6, sr=48000))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "high.wav"
            prepare.write_wav(path, audio * (0.5 / np.abs(audio).max()), 48000)
            encoder = OracleEncoder(name, doc, note)
            result = resynth_wav.guess_wav(encoder, path, normalize="off")
        self.assertEqual(encoder.heard_note, 81)
        self.assertEqual(result["info"]["pitch_normalization"]["shift_semitones"], 0)


if __name__ == "__main__":
    unittest.main()
