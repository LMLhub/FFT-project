"""Regression checks for dimensionless choice sensitivity."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fft_project.eta_estimation import GAMBLE_COLUMNS, _scaled_gap, _safe_wealth, estimate_eta, make_points_gap


class EtaScalingTest(unittest.TestCase):
    def test_additive_wealth_reset(self):
        gains = [108.5, 210., 309.5, 440.]
        data = pd.DataFrame([gains, gains, [-50., 1., 2., 3.], gains], columns=GAMBLE_COLUMNS)
        wealth = np.array([-50., 0., 50., 12.])
        reset = _safe_wealth(data, wealth, "additive")
        np.testing.assert_array_equal(reset, [1000., 1000., 1000., 12.])
        np.testing.assert_array_equal(wealth, [-50., 0., 50., 12.])
        np.testing.assert_allclose(make_points_gap(data, wealth, "additive")(1),
                                   make_points_gap(data, reset, "additive")(1))

    def test_points_example(self):
        data = pd.DataFrame([[.01, .01, 0., 0.]], columns=GAMBLE_COLUMNS)
        gap = make_points_gap(data, [1000.], "multiplicative")
        np.testing.assert_allclose(gap(1.), [10.])
        np.testing.assert_allclose(gap(1. + 1e-10), [10.])

    def test_points_conversion(self):
        data = pd.DataFrame([[10., -4., 3., -1.]] * 2, columns=GAMBLE_COLUMNS)
        wealth = np.array([20., 100.])
        gap = make_points_gap(data, wealth, "additive")
        x = wealth + data.to_numpy().T
        for eta in [-2, 0, 1, 2, 5]:
            a, b, c, d = np.log(x) if eta == 1 else x**(1-eta) / (1-eta)
            np.testing.assert_allclose(gap(eta), wealth**eta * (a+b-c-d) / 2)

    def test_no_centering(self):
        gap = np.array([-2., 0., 1., 6.])
        scaled = _scaled_gap(gap)
        self.assertAlmostEqual(scaled.std(), 1.)
        self.assertEqual(scaled[1], 0.)
        np.testing.assert_allclose(scaled, _scaled_gap(100 * gap))

    def test_constant_gap(self):
        for value in (-3., 0., 3.):
            gap = np.full(5, value)
            np.testing.assert_array_equal(_scaled_gap(gap), np.sign(gap))

    def test_dollars_and_cents(self):
        rng = np.random.default_rng(42)
        wealth = rng.uniform(900, 1500, 80)
        choices = rng.choice(["left", "right"], len(wealth))
        for dynamic in ("additive", "multiplicative"):
            design = pd.DataFrame(rng.normal(0, 0.2, (80, 4)), columns=GAMBLE_COLUMNS)
            if dynamic == "additive":
                design *= 1000
            cents = design * 100 if dynamic == "additive" else design
            first = estimate_eta(design, choices, wealth, dynamic)
            second = estimate_eta(cents, choices, wealth * 100, dynamic)
            for key in ("eta", "beta", "loglik"):
                self.assertAlmostEqual(first[key], second[key], delta=0.001)


if __name__ == "__main__":
    unittest.main()
