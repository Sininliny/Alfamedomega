"""Complexity indicators (amo.complexity/1) on sounds whose answer is known."""
import unittest

import numpy as np

from training.amo import complexity

SR = 16000
T = np.arange(4 * SR) / SR


def partials(level):
    """Twelve harmonics of 220 Hz; level(h) is the log amplitude over time."""
    return sum(np.sin(2 * np.pi * 220 * h * T + h) * np.exp(level(h)) for h in range(1, 13)) / 6


def measured(x):
    out = dict(zip(complexity.KINDS, complexity.measure(x, SR)))
    return dict(out, change_length=out["early_change"] + out["late_change"])


class Indicators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.static = measured(partials(lambda h: -0.2 * h))
        cls.sweep = measured(partials(lambda h: -0.4 * h * T / 4))
        cls.own_ways = measured(partials(lambda h: -0.1 * h + 1.5 * np.sin(2 * np.pi * (0.2 + 0.13 * h) * T + h * h)))

    def test_static_fading_trembling_and_noisy_sounds_are_not_complex(self):
        steady = {
            "fade": partials(lambda h: -0.2 * h - 2 * T),
            "tremolo": partials(lambda h: -0.2 * h) * (1 + 0.6 * np.sin(2 * np.pi * 5 * T)),
            "noise": np.random.default_rng(0).normal(size=T.size) * 0.2,
        }
        for name, values in [("static", self.static)] + [(k, measured(x)) for k, x in steady.items()]:
            with self.subTest(name):
                self.assertLess(values["change_length"], 0.1)
                self.assertLess(values["states"], 1)
                self.assertLess(values["independence"], 0.2)
                self.assertLess(values["turns"], 0.2)

    def test_change_length_counts_only_the_time_that_brings_something_new(self):
        short = measured(partials(lambda h: -0.4 * h * np.clip(T, 0, 1)))
        fast_cycle = measured(partials(lambda h: -0.25 * h * (1 + np.sin(2 * np.pi * T))))
        slow_cycle = measured(partials(lambda h: -0.25 * h * (1 + np.sin(2 * np.pi * T / 4))))
        self.assertGreater(self.sweep["change_length"], short["change_length"] + 0.4)
        self.assertLess(fast_cycle["change_length"], 1.0)              # repeats after 1 s, four times
        self.assertGreater(slow_cycle["change_length"], fast_cycle["change_length"] + 0.4)
        self.assertGreater(self.own_ways["change_length"], 3.0)        # never repeats in 4 s

    def test_early_and_late_change_each_see_only_their_part_of_the_note(self):
        first = measured(partials(lambda h: -0.6 * h * np.clip(T / complexity.EARLY, 0, 1)))
        rest = measured(partials(lambda h: -0.4 * h * np.clip(T - complexity.EARLY, 0, 2)))
        self.assertGreater(first["early_change"], 0.4)
        self.assertLess(first["late_change"], 0.1)
        self.assertLess(rest["early_change"], 0.1)
        self.assertGreater(rest["late_change"], 0.8)
        # Going back to where the early part has been is a change of the late part too.
        back = measured(partials(lambda h: -0.6 * h * np.interp(T, [0, 0.8, 1.2, 3], [0, 1, 1, 0])))
        self.assertGreater(back["late_change"], 0.8)

    def test_independence_and_turns_separate_one_movement_from_many(self):
        self.assertLess(self.sweep["independence"], 1.2)
        self.assertGreater(self.own_ways["independence"], 3)
        self.assertLess(self.sweep["turns"], 1)
        self.assertGreater(self.own_ways["turns"], 4)

    def test_states_count_separate_timbres(self):
        shapes = (lambda h: -0.4 * h, lambda h: -0.4 * (12 - h),
                  lambda h: -0.8 * (h % 2), lambda h: -0.8 * ((h + 1) % 2))
        jumps = measured(partials(lambda h: np.array([s(h) for s in shapes])[T.astype(int)]))
        self.assertAlmostEqual(jumps["states"], 3, delta=1)

    def test_level_and_silence(self):
        x = partials(lambda h: -0.4 * h * T / 4)
        np.testing.assert_allclose(complexity.measure(x * 0.05, SR), complexity.measure(x, SR), rtol=1e-6)
        np.testing.assert_array_equal(complexity.measure(np.zeros(SR), SR), np.zeros(len(complexity.KINDS)))
        self.assertTrue(np.isfinite(complexity.measure(np.zeros(100), SR)).all())


if __name__ == "__main__":
    unittest.main()
