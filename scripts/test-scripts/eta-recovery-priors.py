# eta recovery with a range of priors, to see the role of the prior
# three panels: tight, default, broad prior; fixed wealth 1000, 160 gambles
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from fft_project.prepare_experimental_data import prepare_experimental_data
from fft_project.eta_estimation import estimate_eta, _mean_isoelastic_utility, _safe_wealth, _scaled_gap

TRUE_ETA_VALUES = [-2, -1, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
FIXED_WEALTH = 1000.0
REPETITIONS = 20
TARGET = 1.5
COL = {"additive": "tab:blue", "multiplicative": "tab:orange"}

# three priors from tight to broad (sd on eta, sd on log_beta)
PRIORS = [
    ("tight prior (eta sd 1)",     {"eta_mean": 0, "eta_sd": 1.0,  "log_beta_mean": 0, "log_beta_sd": 0.5}),
    ("default prior (eta sd 2.5)", {"eta_mean": 0, "eta_sd": 2.5,  "log_beta_mean": 0, "log_beta_sd": 1.5}),
    ("broad prior (eta sd 10)",    {"eta_mean": 0, "eta_sd": 10.0, "log_beta_mean": 0, "log_beta_sd": 5.0}),
]


def gap(design, wealth, dyn, eta):
    sw = _safe_wealth(design, np.full(len(design), wealth), dyn)
    L = _mean_isoelastic_utility(design["gamma_left_up"].to_numpy(float),
                                 design["gamma_left_down"].to_numpy(float), sw, dyn, eta)
    R = _mean_isoelastic_utility(design["gamma_right_up"].to_numpy(float),
                                 design["gamma_right_down"].to_numpy(float), sw, dyn, eta)
    return L - R


def make_choices(design, dyn, eta, seed):
    g = gap(design, FIXED_WEALTH, dyn, eta)
    p = 1.0 / (1.0 + np.exp(-TARGET * _scaled_gap(g)))
    rng = np.random.default_rng(seed)
    return np.where(rng.random(len(p)) < p, "left", "right")


def main():
    gd, _ = prepare_experimental_data(PROJECT_ROOT / "data/all_active_phase_data.csv")
    designs = {"additive": gd[0].sample(n=160, random_state=0).reset_index(drop=True),
               "multiplicative": gd[1].sample(n=160, random_state=0).reset_index(drop=True)}
    w = np.full(160, FIXED_WEALTH)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for ax, (label, prior) in zip(axes, PRIORS):
        for dyn, design in designs.items():
            means, sds = [], []
            for eta in TRUE_ETA_VALUES:
                rec = [estimate_eta(design, make_choices(design, dyn, eta, s), w, dyn,
                                    method="map", priors=prior)["eta"]
                       for s in range(REPETITIONS)]
                means.append(np.mean(rec)); sds.append(np.std(rec))
            ax.errorbar(TRUE_ETA_VALUES, means, yerr=sds, fmt="o", color=COL[dyn], capsize=3, label=dyn)
        ax.plot(TRUE_ETA_VALUES, TRUE_ETA_VALUES, "--", color="grey", label="guessed right")
        ax.set_title(label); ax.set_xlabel("true eta")
        print(label, "done")
    axes[0].set_ylabel("recovered eta"); axes[0].legend(loc="lower right")
    fig.suptitle("eta recovery with different priors (fixed wealth 1000, 160 gambles, 20 simulations, mean +/- 1 SD)")
    fig.tight_layout()
    out = PROJECT_ROOT / "figures" / "eta_recovery_priors.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150); print("saved", out)


if __name__ == "__main__":
    main()
