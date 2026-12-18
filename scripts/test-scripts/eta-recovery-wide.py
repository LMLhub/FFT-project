"""Paired MAP recovery experiment over a wider eta range."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fft_project.eta_estimation import (DEFAULT_PRIORS, GAMBLE_COLUMNS, _BOUNDS,
                                       _safe_wealth, _scaled_gap, make_points_gap)
from fft_project.prepare_experimental_data import prepare_experimental_data

OUT = ROOT / "figures"
ETAS = np.arange(-10, 11)
REPS = 20
BOUNDS = [(-12, 12), _BOUNDS[1]]
LABELS = ["Original", "Scaled"]
DYNAMICS = ["additive", "multiplicative"]


def make_gap(data, dynamic):
    w = _safe_wealth(data, data.wealth.to_numpy(), dynamic)
    gamma = data[GAMBLE_COLUMNS].to_numpy(float).T
    x = w + gamma if dynamic == "additive" else w * np.exp(gamma)
    assert np.all(x > 0)
    logs = np.log(x)

    def gap(eta):
        # The common constant in isoelastic utility cancels between gambles.
        if (dynamic == "additive" and eta == 0) or (dynamic == "multiplicative" and eta == 1):
            # Cancel wealth analytically so exact payoff ties stay ties.
            a, b, c, d = gamma
            return ((a + b) - (c + d)) / 2
        q = 1 - eta
        a, b, c, d = logs if q == 0 else np.expm1(q * logs) / q if abs(q) < .01 else np.exp(q * logs) / q
        return ((a - c) + (b - d)) / 2
    return gap


def penalty(eta, b):
    p = DEFAULT_PRIORS
    return .5 * (((eta - p["eta_mean"]) / p["eta_sd"])**2 +
                 ((b - p["log_beta_mean"]) / p["log_beta_sd"])**2)


def starts(gap, choices, modes=(False, True)):
    # Screen the whole range before continuous refinement. For fixed eta,
    # the softplus term is shared by every simulated choice vector.
    grid = np.linspace(*BOUNDS[0], 241)
    b = np.linspace(*BOUNDS[1], 71)
    beta = np.exp(b)
    raw = np.array([gap(e) for e in grid])
    for scaled in modes:
        gaps = np.array([_scaled_gap(g) for g in raw]) if scaled else raw
        losses = np.maximum(gaps, 0) @ (1 - choices.T) + np.maximum(-gaps, 0) @ choices.T
        best = np.full(len(choices), np.inf)
        points = np.zeros((len(choices), 2))
        for e, g, loss in zip(grid, gaps, losses):
            common = np.log1p(np.exp(-beta[:, None] * np.abs(g))).sum(axis=1)
            scores = (common + penalty(e, b))[:, None] + beta[:, None] * loss
            idx = scores.argmin(axis=0)
            values = scores[idx, np.arange(len(choices))]
            mask = values < best
            best[mask] = values[mask]
            points[mask, 0] = e
            points[mask, 1] = b[idx[mask]]
        yield scaled, points


def fit(gap, y, scaled, start):
    sign = 1 - 2 * y

    def objective(params):
        eta, b = params
        g = gap(eta)
        z = np.exp(b) * (_scaled_gap(g) if scaled else g)
        return np.logaddexp(0, sign * z).sum() + penalty(eta, b)

    simplex = start + np.array([[0, 0], [.025 if start[0] < 12 else -.025, 0],
                                [0, .05 if start[1] < 8 else -.05]])
    result = minimize(objective, start, method="Nelder-Mead", bounds=BOUNDS,
                      options={"initial_simplex": simplex})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def eut_probabilities(g, random_pct=30):
    """Choose uniformly on random trials and maximize EU otherwise, splitting ties."""
    return 0.5 + (100 - random_pct) / 200 * np.sign(g)


def simulate(raw=False, eut=False, random_pct=30, scaled_only=False, eut_scaled=True, points=False):
    designs, _ = prepare_experimental_data(ROOT / "data/all_active_phase_data.csv")
    rows = []
    for i, (dynamic, data) in enumerate(zip(DYNAMICS, designs)):
        gap = make_gap(data, dynamic)
        rng = np.random.default_rng(2026 + i)
        probs = []
        for e in ETAS:
            g = gap(e)
            if eut:
                p = eut_probabilities(g, random_pct)
            else:
                p = expit(1.5 * (g if raw else _scaled_gap(g)))
            probs.append(p)
            if raw and e in (-10, -1, 0, 1, 2, 3, 5, 10):
                print(dynamic, e, "near deterministic", np.mean(np.abs(p-.5) >= .49),
                      "near random", np.mean(np.abs(p-.5) <= .01))
        choices = np.vstack([rng.random((REPS, len(data))) < p for p in probs]).astype(float)
        if points:
            # Keep the same random draws as earlier plots, then exclude trials
            # without positive pre-choice wealth for the marginal utility rule.
            valid = _safe_wealth(data, data.wealth.to_numpy(), dynamic) > 0
            data = data.loc[valid]
            choices = choices[:, valid]
            print(dynamic, len(data), "trials with positive working wealth")
            gap = make_points_gap(data, data.wealth.to_numpy(), dynamic)
            modes = (False,)
        elif eut:
            modes = (eut_scaled,)
        else:
            modes = (True,) if scaled_only else (False,) if raw else (False, True)
        for scaled, initial in starts(gap, choices, modes):
            label = "Points" if points else LABELS[scaled]
            for j, (y, start) in enumerate(zip(choices, initial)):
                eta, b = fit(gap, y, scaled, start)
                rows.append((label, dynamic, ETAS[j // REPS], j % REPS, eta, np.exp(b)))
            print(dynamic, label, len(initial), "fits complete")
    return pd.DataFrame(rows, columns=["model", "dynamic", "true_eta", "rep", "eta", "beta"])


GENERATORS = {"points": 1 / 95, "unscaled": 1.5, "scaled": 1.5}


def compare_points_fit():
    """Use matching trials and uniform draws for three logistic generators."""
    designs, _ = prepare_experimental_data(ROOT / "data/all_active_phase_data.csv")
    results = []
    for i, (dynamic, data) in enumerate(zip(DYNAMICS, designs)):
        subset = []
        valid = _safe_wealth(data, data.wealth.to_numpy(), dynamic) > 0
        design = data.loc[valid]
        points = make_points_gap(design, design.wealth.to_numpy(), dynamic)
        utility = make_gap(design, dynamic)
        rng = np.random.default_rng(2026 + i)
        for eta in ETAS:
            draws = rng.random((REPS, len(data)))[:, valid]
            gap = utility(eta)
            predictors = {"points": points(eta), "unscaled": gap, "scaled": _scaled_gap(gap)}
            for name, beta in GENERATORS.items():
                for rep, y in enumerate(draws < expit(beta * predictors[name])):
                    subset.append((name, beta, dynamic, eta, rep, y))
        choices = np.stack([r[-1] for r in subset]).astype(float)
        _, initial = next(starts(points, choices, (False,)))
        for row, y, start in zip(subset, choices, initial):
            eta, b = fit(points, y, False, start)
            results.append((*row[:-1], "Points", eta, np.exp(b)))
        print(dynamic, len(design), "trials,", len(subset), "fits complete")
    return pd.DataFrame(results, columns=["generator", "true_beta", "dynamic", "true_eta",
                                         "rep", "model", "eta", "beta"])


def plot(results, raw=False, eut=False, random_pct=30, generator=None):
    for label, suffix in zip([*LABELS, "Points"], ["", "_scaled", "_points"]):
        if label not in results.model.values:
            continue
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        ax.plot([-10, 10], [-10, 10], "--", color="#808893", lw=1.4, label="Perfect recovery")
        for dyn, color, marker in zip(DYNAMICS, ["#1764a5", "#cf590e"], ["o", "x"]):
            group = results[(results.model == label) & (results.dynamic == dyn)]
            values = group.eta.to_numpy().reshape(len(ETAS), REPS)
            ax.errorbar(ETAS, values.mean(1), yerr=values.std(1), fmt=marker,
                        color=color, mfc="none", ms=7, capsize=3, lw=1.3, label=dyn.title())
        ax.set(xlim=(-10.7, 10.7), ylim=(-12.5, 12.5), xticks=ETAS[::2],
               yticks=np.arange(-12, 13, 2), xlabel="True eta", ylabel="Recovered eta")
        title = "Unscaled simulation and estimation   |   True β = 1.5" if raw else f"{label} model   |   Eta recovery with observed wealth"
        if raw and label == "Scaled":
            title = "Unscaled simulation (β = 1.5)   |   Scaled estimation"
        if eut:
            estimation = "Unscaled" if label == "Original" else label
            title = f"{random_pct}% random, {100-random_pct}% EUT   |   {estimation} estimation"
        if generator:
            name = {"points": "Points", "unscaled": "Unscaled", "scaled": "SD-scaled"}[generator]
            title = f"{name} simulation   |   Points-based estimation"
        ax.set_title(title, loc="left",
                     fontsize=15, pad=36, weight="bold")
        subtitle = "Mean and one standard deviation across 20 simulations per value"
        if generator:
            sensitivity = "1/95 per point" if generator == "points" else "1.5"
            subtitle = f"True β = {sensitivity}    ·    Mean ± 1 SD across 20 simulations per η"
        ax.text(0, 1.025, subtitle,
                transform=ax.transAxes, color="#455569")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False)
        if raw:
            suffix = "_unscaled_sim_scaled_fit" if label == "Scaled" else "_both_unscaled"
        if eut:
            suffix = f"_random{random_pct}_eut{100-random_pct}_{estimation.lower()}"
        if generator:
            suffix = f"_{generator}_sim_points_fit"
        fig.savefig(OUT / f"eta_recovery{suffix}_minus10_to_10.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-points-fit", action="store_true",
                      help="Fit the points rule to all three logistic generators.")
    mode.add_argument("--both-unscaled", action="store_true",
                        help="Generate with raw beta 1.5 and fit only the raw model.")
    mode.add_argument("--unscaled-sim-scaled-fit", action="store_true",
                      help="Generate with raw beta 1.5 and fit the scaled model.")
    mode.add_argument("--eut", action="store_true",
                      help="Simulate random and EUT choices and fit scaled logistic choices.")
    mode.add_argument("--eut-unscaled", action="store_true",
                      help="Simulate random and EUT choices and fit unscaled logistic choices.")
    mode.add_argument("--eut-points", action="store_true",
                      help="Simulate EUT choices and fit the points rule (default 0%% random).")
    parser.add_argument("--random-pct", type=int, metavar="PERCENT",
                        help="Percentage of random choices (default 0 for points, 30 otherwise).")
    args = parser.parse_args()
    raw = args.both_unscaled or args.unscaled_sim_scaled_fit
    eut = args.eut or args.eut_unscaled or args.eut_points
    if args.random_pct is not None and (not eut or not 0 <= args.random_pct <= 100):
        parser.error("--random-pct requires an EUT mode and a percentage from 0 to 100")
    if args.compare_points_fit:
        fits = compare_points_fit()
        fits.to_csv(OUT / "eta_recovery_logistic_points_fit.csv", index=False)
        for generator in GENERATORS:
            plot(fits[fits.generator == generator], generator=generator)
        sys.exit(0)
    pct = (0 if args.eut_points else 30) if args.random_pct is None else args.random_pct
    results = simulate(raw, eut, pct, scaled_only=args.unscaled_sim_scaled_fit,
                       eut_scaled=not args.eut_unscaled, points=args.eut_points)
    estimation = "points" if args.eut_points else "unscaled" if args.eut_unscaled else "scaled"
    suffix = f"_random{pct}_eut{100-pct}_{estimation}" if eut else "_both_unscaled" if raw else ""
    if args.unscaled_sim_scaled_fit:
        suffix = "_unscaled_sim_scaled_fit"
    results.to_csv(OUT / f"eta_recovery{suffix}_minus10_to_10.csv", index=False)
    plot(results, raw, eut, pct)
