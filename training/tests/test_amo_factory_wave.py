import json
import unittest
from pathlib import Path

import numpy as np

from training.amo import factory_wave as fw
from training.amo import wave_features as wf

ROOT = Path(__file__).resolve().parents[2]


class FactoryWaveTests(unittest.TestCase):
    def test_committed_calibration_loads(self):
        calibration = fw.load_calibration()
        self.assertEqual(len(calibration.quantiles), 8)

    def test_descriptor_units_are_the_secant_over_the_gain_window(self):
        calibration = wf.Calibration(tuple(tuple(np.linspace(0, 10, 101)) for _ in range(8)))
        units, p0 = fw.descriptor_units(calibration, np.full(8, 5.0), gain=0.25)
        np.testing.assert_allclose(p0, 0.5)
        np.testing.assert_allclose(units, 2.5)
        # near the top the window is one-sided but still measured per percentile of gain
        units, _ = fw.descriptor_units(calibration, np.full(8, 9.5), gain=0.25)
        np.testing.assert_allclose(units, 2.5)

    def test_groups_tie_voices_and_skip_driven_parameters(self):
        sound = fw.Sound(json.loads((ROOT / "programs/factory/harmonic-field.amo.json").read_text()))
        names = [g["name"] for g in sound.groups]
        self.assertEqual(names[:4], ["attack", "decay", "sustain", "release"])
        self.assertEqual(len(sound.groups[0]["indices"]), 8)
        metadata = {m["index"]: m for m in sound.doc["parameter_metadata"]}
        for g in sound.groups:
            for i in g["indices"]:
                self.assertFalse(metadata[i]["driven"])
        np.testing.assert_allclose(sound.values(np.zeros(len(sound.groups))), [g["value"] for g in sound.groups])

    def test_generated_table_matches_the_exported_programs(self):
        text = (ROOT / "src/tensor_plugin/src/FactoryWaveFeatures.inc").read_text()
        import re
        entries = {}
        for program, d, k, v in re.findall(r'\{"([a-z-]+)", (\d+), (\d+), ([-0-9.e]+)\}', text):
            entries.setdefault(program, {})[(int(d), int(k))] = float(v)
        for path in sorted((ROOT / "programs/factory").glob("*.amo.json")):
            document = json.loads(path.read_text())
            program = document["preset"]["id"]
            if program not in entries:
                self.assertNotIn("wave_features", document)
                continue
            m = document["wave_features"]["matrix"]
            values = np.asarray(m["values"]).reshape(m["shape"])
            expected = np.zeros_like(values)
            for (d, k), v in entries[program].items():
                expected[d, k] = v
            np.testing.assert_allclose(values, expected)


if __name__ == "__main__":
    unittest.main()
