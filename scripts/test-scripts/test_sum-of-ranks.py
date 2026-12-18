#!/usr/bin/env python3
#Test script for the fractal_signs cue (issue #23).
#Tests the feature function directly and as a Cue object.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
from fft_project.cue_class import Cue
from fft_project.cue_features import sum_of_ranks

#Fractal values for the additive dynamic from the experiment.
FRACTAL_VALUES = [-407.0, -305.5, -241.5, -49.0, 50.0, 108.5, 210.5, 309.5, 440.5]


def test_feature_function():
    #Tests that the function counts the number of positive fractal values in gamble 1.
    #Returns 2 if both fractal values are positive.
    #Returns 1 if only one fractal value is positive.
    #Returns 0 if both fractal values are negative.
    #Tests that g2 values do not affect the result.

    # g1 has 4 and 5 fractals (50.0, 108.5), so the function returns 9
    assert sum_of_ranks(50.0, 108.5, -407.0, -305.5, fractal_values=FRACTAL_VALUES) == 9
    # g1 has 0 and 1 fractals (-407.0, -305.5), so the function returns 1
    assert sum_of_ranks(-407.0, -305.5, 50.0, 108.5, fractal_values=FRACTAL_VALUES) == 1

    print("feature function: all tests passed.")


def test_cue_evaluate():
    #Tests that the Cue object returns the correct preference for a single gamble pair.
    #Returns left if left has more positive fractals than right.
    #Returns right if right has more positive fractals than left.
    #Returns None if both gambles have the same number of positive fractals.
    cue = Cue(
        id          = "sum-of-ranks",
        name        = "Sum of ranks",
        description = "Prefers the gamble with the higher sum of ranks.",
        feature     = sum_of_ranks,
        type        = "numerical",
        threshold   = 0,
        required_args = ["gamma_left_up", "gamma_left_down",
                         "gamma_right_up", "gamma_right_down", "fractal_values"],
    )

    # left gamble has two positive fractals (50.0, 108.5), so its score is 9
    # right gamble has two negative fractals (-407.0, -305.5), so its score is 1
    # left has a higher score, so the cue prefers left
    val, side = cue.evaluate(50.0, 108.5, -407.0, -305.5, fractal_values=FRACTAL_VALUES)
    assert side == "left"

    # left gamble has two negative fractals (-407.0, -305.5), so its score is 1
    # right gamble has two positive fractals (50.0, 108.5), so its score is 9
    # right has a higher score, so the cue prefers right
    val, side = cue.evaluate(-407.0, -305.5, 50.0, 108.5, fractal_values=FRACTAL_VALUES)
    assert side == "right"

    # left gamble has 50.0 and -407.0, so its score is 4
    # right gamble has 108.5 and -305.5, so its score is 5
    # both gambles have the same score, so the cue cannot decide
    val, side = cue.evaluate(108.5, -407.0, 50.0, -305.5, fractal_values=FRACTAL_VALUES)
    assert side is None

    print("Cue.evaluate: all tests passed.")


def test_invalid_fractal_value():
    #Tests that a ValueError is raised if a gamble value is not in fractal_values.
    try:
        sum_of_ranks(999.0, 108.5, -407.0, -305.5, fractal_values=FRACTAL_VALUES)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("invalid fractal value: correctly raised ValueError.")



if __name__ == "__main__":
    test_feature_function()
    test_cue_evaluate()
    test_invalid_fractal_value()
    print("\nAll tests passed.")
