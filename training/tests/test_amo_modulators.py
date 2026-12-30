"""Slow modulators at zero depth: the sound stays the same until a depth is turned up."""
import copy
import unittest

import numpy as np

from training.amo import complexity, controls, modulators
from training.amo.corpus import prepare, wav_to_preset

NATIVE = prepare.LIB.exists()


def construction(family, seed=1):
    doc, bounds, _, metadata = prepare.make_document(family, np.random.default_rng(seed).random(64))
    return doc, metadata, bounds


def held(doc, note=60):
    from training.amo.native import NativeRuntime
    with NativeRuntime(doc, float(controls.SR), prepare.LIB) as runtime:
        return prepare.audible(doc, runtime.render(midi=controls.performance(note, 0.8, 3.0, 2.5)))


@unittest.skipUnless(NATIVE, "native tensor library not built")
class Modulators(unittest.TestCase):
    def test_same_sound_at_zero_and_more_complex_when_turned_up(self):
        for family in ("additive_dense12", "sine_fm", "saw_lowpass"):
            with self.subTest(family):
                doc, metadata, bounds = construction(family)
                moving, added = modulators.add_modulators(doc, metadata, bounds)
                self.assertEqual({a["group"] for a in added}, set(modulators.GROUPS))
                values = moving["tensors"]["parameters"]["values"]
                self.assertTrue(all(values[a["index"]] == 0.0 for a in added))
                n = len(doc["instances"])
                self.assertEqual(moving["instances"][:n], doc["instances"])
                still = held(doc)
                np.testing.assert_array_equal(held(moving), still)
                full = copy.deepcopy(moving)
                for a in added:
                    full["tensors"]["parameters"]["values"][a["index"]] = 1.0
                changed = held(full)
                self.assertTrue(np.isfinite(changed).all())
                self.assertGreater(np.abs(changed - still).max(), 1e-3)
                if family != "saw_lowpass":       # its own envelope already moves
                    self.assertGreater(complexity.measure(changed, controls.SR)[:2].sum(),
                                       complexity.measure(still, controls.SR)[:2].sum() + 0.5)

    def test_early_and_late_change_their_own_part_of_every_note(self):
        from training.amo.native import NativeRuntime
        moving, added = modulators.add_modulators(*construction("additive_dense12"))
        # The same note twice, the second while the first still rings: gate off for 40 ms.
        off, again, second = (int(s * controls.SR) for s in (1.6, 1.64, 1.0))
        midi = np.zeros((again + int(1.6 * controls.SR), 3), np.float32)
        midi[:, 0], midi[:, 1], midi[:, 2] = 220.0, 0.8, 1.0
        midi[off:again, 2] = 0.0

        def play(group):
            doc = copy.deepcopy(moving)
            for a in added:
                doc["tensors"]["parameters"]["values"][a["index"]] = float(a["group"] == group)
            with NativeRuntime(doc, float(controls.SR), prepare.LIB) as runtime:
                return prepare.audible(doc, runtime.render(midi=midi))

        still = play(None)
        edge = int((complexity.EARLY + 0.01) * controls.SR)
        for start in (0, again):
            for group, quiet, moved in (("early", slice(edge, second), slice(0, edge // 2)),
                                        ("late", slice(0, edge - 400), slice(edge + 3000, off))):
                with self.subTest(group=group, start=start):
                    difference = np.abs(play(group) - still)[start:]
                    # The early line of the second note takes over within a millisecond or two.
                    self.assertLess(difference[quiet][100:].max(), 1e-5)
                    self.assertGreater(difference[moved].max(), 3e-3)

    def test_struck_sounds_are_left_alone(self):
        doc, metadata, bounds = construction("impulse_modal12")
        same, added = modulators.add_modulators(doc, metadata, bounds)
        self.assertIs(same, doc)
        self.assertEqual(added, [])


@unittest.skipUnless(NATIVE, "native tensor library not built")
class XControls(unittest.TestCase):
    def test_knobs_turn_every_voice_and_shared_depths_stay_in_range(self):
        from training.amo.native import NativeRuntime
        mono, added = controls.with_modulators(construction("sine_fm")[0], "sine_fm")
        coordinates = [{"tensor": "parameters", "index": a["index"], "min": 0.0, "max": 1.0, "log": False,
                        "name": a["name"]} for a in added]
        first = [1.0] + [0.0] * (len(added) - 1)
        block = {"coordinates": coordinates, "banks": {"D": [
            {"name": "early_change", "directions": [first, first]},
            {"name": "turns", "directions": [[1.0] * len(added)] * 2}]}}
        voices, stride = 4, len(mono["tensors"]["parameters"]["values"])
        knobs, depths = controls._x_controls(block, voices, voices * stride)
        self.assertEqual(knobs["labels"], ["Early change", "Turns"])
        self.assertEqual(knobs["values"], [0.0, 0.0])
        turn = np.array(knobs["matrix"]["values"]).reshape(knobs["matrix"]["shape"])
        spread = np.array(depths["matrix"]["values"]).reshape(depths["matrix"]["shape"])
        self.assertEqual(turn[0].tolist(), [1.0, 1.0])            # both turn this depth; the layer range caps it
        self.assertEqual(depths["ranges"], [[0.0, 1.0]] * len(added))
        for k, a in enumerate(added):
            self.assertEqual(np.flatnonzero(spread[:, k]).tolist(), [a["index"] + v * stride for v in range(voices)])
        with NativeRuntime(wav_to_preset.make_preset(mono, "fm", voices=voices), 48000.0, prepare.LIB):
            pass
        # A knob that also moves something else is not an X control of this kind.
        coordinates[0] = dict(coordinates[0], name="attack s")
        self.assertEqual([layer["labels"] for layer in controls._x_controls(block, voices, voices * stride)], [])


if __name__ == "__main__":
    unittest.main()
