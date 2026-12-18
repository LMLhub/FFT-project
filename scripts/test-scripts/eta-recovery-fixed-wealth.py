# eta recovery with FIXED wealth (no wealth updates), at three wealth levels
# one panel per wealth level: 100, 1000, 10000; 160 gambles, 20 simulations, mean +/- 1 SD
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from fft_project.prepare_experimental_data import prepare_experimental_data
from fft_project.eta_estimation import estimate_eta, _mean_isoelastic_utility, _safe_wealth, _scaled_gap

TRUE_ETA_VALUES = [-2, -1, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
FIXED_WEALTH_LEVELS = [100, 1000, 10000]
NUMBER_OF_GAMBLES = 160
REPETITIONS = 20
TARGET_DECISION_SPREAD = 1.5
CONDITION_COLOURS = {"additive": "tab:blue", "multiplicative": "tab:orange"}


def utility_gap(design, wealth, dynamic, eta):
    safe_wealth = _safe_wealth(design, wealth, dynamic)
    left = _mean_isoelastic_utility(
        design["gamma_left_up"].to_numpy(float),
        design["gamma_left_down"].to_numpy(float), safe_wealth, dynamic, eta)
    right = _mean_isoelastic_utility(
        design["gamma_right_up"].to_numpy(float),
        design["gamma_right_down"].to_numpy(float), safe_wealth, dynamic, eta)
    return left - right


def recover(design, dynamic, fixed_wealth):
    # wealth is the same fixed value on every trial, no updates
    wealth = np.full(len(design), float(fixed_wealth))
    means, spreads = [], []
    for true_eta in TRUE_ETA_VALUES:
        gap = utility_gap(design, wealth, dynamic, true_eta)
        true_beta = TARGET_DECISION_SPREAD
        prob_left = 1.0 / (1.0 + np.exp(-true_beta * _scaled_gap(gap)))
        recovered = []
        for rep in range(REPETITIONS):
            rng = np.random.default_rng(rep)
            choices = np.where(rng.random(len(prob_left)) < prob_left, "left", "right")
            recovered.append(estimate_eta(design, choices, wealth, dynamic, method="map")["eta"])
        recovered = np.array(recovered)
        means.append(recovered.mean())
        spreads.append(recovered.std())
    return np.array(means), np.array(spreads)


def main():
    gamble_data, _ = prepare_experimental_data(PROJECT_ROOT / "data/all_active_phase_data.csv")
    add = gamble_data[0].sample(n=NUMBER_OF_GAMBLES, random_state=0).reset_index(drop=True)
    mul = gamble_data[1].sample(n=NUMBER_OF_GAMBLES, random_state=0).reset_index(drop=True)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for axis, fixed_wealth in zip(axes, FIXED_WEALTH_LEVELS):
        for dynamic, design in [("additive", add), ("multiplicative", mul)]:
            means, spreads = recover(design, dynamic, fixed_wealth)
            axis.errorbar(TRUE_ETA_VALUES, means, yerr=spreads, fmt="o",
                          color=CONDITION_COLOURS[dynamic], capsize=3, label=dynamic)
        axis.plot(TRUE_ETA_VALUES, TRUE_ETA_VALUES, "--", color="grey", label="guessed right")
        nominal = np.full(len(add), float(fixed_wealth))
        resets = np.count_nonzero(_safe_wealth(add, nominal, "additive") != nominal)
        axis.set_title(f"Wealth = {fixed_wealth:,}\nAdditive resets to 1,000: {resets}/{len(add)}")
        axis.set_xlabel("true eta")
        print(f"wealth {fixed_wealth} done")

    axes[0].set_ylabel("recovered eta")
    axes[0].legend(loc="lower right")
    figure.suptitle("Eta recovery by starting wealth (160 gambles, 20 simulations, mean ± 1 SD)")
    figure.tight_layout()
    out = PROJECT_ROOT / "figures" / "eta_recovery_fixed_wealth.png"
    out.parent.mkdir(exist_ok=True)
    figure.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
