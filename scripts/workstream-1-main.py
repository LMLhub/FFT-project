#!/usr/bin/env python3
"""Run the Workstream 1 analysis on the experimental gambles."""

import logging
import sys
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fft_project.analysis_compare import (
    accuracy_table,
    growth_rate_accuracies,
    participant_accuracy_coordinates,
    participant_eta_profiles,
    plot_participant_accuracy_comparison,
)
from fft_project.config import (
    parse_args,
    read_config_file,
    read_dotenv,
    save_config,
    setup_logging,
    setup_output_folders,
    setup_run_id,
)
from fft_project.create_cues_ffts import create_cues_ffts
from fft_project.decision_class import FFT
from fft_project.experiment_class import Experiment
from fft_project.prepare_experimental_data import prepare_experimental_data

DYNAMICS = ("additive", "multiplicative")
GROWTH_RATE_ID = "fft_gr"
RUN = 1
RANDOM_SEED = 42

# Each pair defines one row of Figure 4, in column order.
FFT_PAIRS = (
    ("fft_aw_1_a", "fft_aw_1_m"),
    ("fft_aw_2_a", "fft_aw_2_m"),
    ("fft_pb_1_a", "fft_pb_1_m"),
    ("fft_pb_1_aw_1_a", "fft_pb_1_aw_1_m"),
    ("fft_fs", "fft_fs"),
    ("fft_fs_aw_1_a", "fft_fs_aw_1_m"),
    ("pri_a", "pri_m"),
    ("pri_nl_a", "pri_nl_m"),
    ("fft-ph-rank", "fft-ph-rank"),
)
OBSERVED_CHOICES = ("experiment_a", "experiment_m")


def run_experiments(config):
    """Evaluate each rule once per dynamic and attach the observed choices."""
    gambles, observations = prepare_experimental_data(
        PROJECT_ROOT / "data" / "all_active_phase_data.csv"
    )
    simulation = config["gamble_simulation"]
    experiments = []

    for column, dynamic in enumerate(DYNAMICS):
        suffix = ("a", "m")[column]
        gamble_data = gambles[column]
        fractals = simulation[("fractals_add", "fractals_mul")[column]]
        gamble_data["fractal_values"] = [fractals.copy() for _ in range(len(gamble_data))]
        gamble_data["tol_relative"] = 2
        gamble_data["dynamic"] = dynamic

        fft_ids = [GROWTH_RATE_ID, *(pair[column] for pair in FFT_PAIRS)]
        experiment = Experiment(
            id=f"exp-{suffix}",
            name=f"{dynamic.capitalize()} experiment",
            dynamic=dynamic,
            description="Experiment using the experimental gamble data.",
            gamble_data=gamble_data,
            ffts=[FFT.FFT_registry[fft_id] for fft_id in fft_ids],
        )
        results = experiment.run_experiment(wealth_update="data", random_seed=RANDOM_SEED)
        experiment.results = pd.concat([results, observations[column]], axis=1)
        experiments.append(experiment)

    return experiments


def save_accuracy_figure(experiments, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True, sharey=True)
    for column, (axis, experiment) in enumerate(zip(axes, experiments)):
        observed_id = OBSERVED_CHOICES[column]
        plot_participant_accuracy_comparison(
            experiment.results,
            [fft.id for fft in experiment.ffts],
            observed_id,
            observed_id,
            GROWTH_RATE_ID,
            ax=axis,
            title=f"FFT accuracy - {experiment.dynamic.capitalize()} dynamics",
            x_label="Experimental data",
            y_label="Growth-rate maximisation",
        )
    figure.subplots_adjust(wspace=0.4, bottom=0.28)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_accuracy_table(experiments, scores_by_dynamic, path):
    columns = ["fft_id", "acc_min", "acc_max", "acc_mean", "wacc_min",
               "wacc_max", "wacc_mean", "cacc_min", "cacc_max", "cacc_mean"]
    tables = []
    for experiment, observed_id in zip(experiments, OBSERVED_CHOICES):
        fft_ids = [fft.id for fft in experiment.ffts] + [observed_id]
        rows = accuracy_table(
            experiment, fft_ids, RUN, observed_id,
            growth_scores=scores_by_dynamic[experiment.dynamic],
        )
        tables.append(pd.DataFrame(rows, columns=columns).assign(Dynamic=experiment.dynamic))

    pd.concat(tables, ignore_index=True).round(2).to_csv(path, index=False)


def save_eta_figure(experiments, path):
    etas = np.linspace(-1, 5, 31)
    scatter_scores = [
        participant_accuracy_coordinates(
            experiment.results, [pair[column] for pair in FFT_PAIRS],
            observed_id, observed_id, GROWTH_RATE_ID, runs=RUN,
        )
        for column, (experiment, observed_id) in enumerate(zip(experiments, OBSERVED_CHOICES))
    ]
    all_scores = np.concatenate([scores for dynamic in scatter_scores for scores in dynamic.values()])
    lower = min(np.nanmin(all_scores), 0.5)
    upper = max(np.nanmax(all_scores), 0.5)
    padding = max(0.005, 0.01 * (upper - lower))
    accuracy_limits = (max(0, lower - padding), min(1, upper + padding))
    first_tick = int(np.ceil(10 * accuracy_limits[0]))
    last_tick = int(np.floor(10 * accuracy_limits[1]))
    accuracy_ticks = np.arange(first_tick, last_tick + 1) / 10

    row_count = len(FFT_PAIRS)
    figure = plt.figure(figsize=(11, 2.25 * row_count), layout="constrained")
    grid = figure.add_gridspec(
        row_count + 1, 5, height_ratios=[0.18, *([1] * row_count)],
        width_ratios=[1, 1, 0.18, 1, 1],
    )
    plot_columns = (0, 1, 3, 4)
    axes = np.empty((row_count, len(plot_columns)), dtype=object)
    for column, grid_column in enumerate(plot_columns):
        axes[0, column] = figure.add_subplot(grid[1, grid_column])
        for row in range(1, row_count):
            axes[row, column] = figure.add_subplot(
                grid[row + 1, grid_column],
                sharex=axes[0, column], sharey=axes[0, column],
            )
        for axis in axes[:-1, column]:
            axis.tick_params(labelbottom=False)

    for column, experiment in enumerate(experiments):
        observed_id = OBSERVED_CHOICES[column]
        fft_ids = [pair[column] for pair in FFT_PAIRS]
        profiles = participant_eta_profiles(
            experiment.gamble_data,
            experiment.results,
            [observed_id, GROWTH_RATE_ID, *fft_ids],
            etas,
            experiment.dynamic,
            run=RUN,
            random_seed=RANDOM_SEED,
        )

        eta_column = 2 * column
        grid_column = plot_columns[eta_column]
        heading = figure.add_subplot(grid[0, grid_column:grid_column + 2])
        heading.set_axis_off()
        heading.text(
            0.5, 0.5, experiment.dynamic.capitalize(),
            ha="center", va="center", fontweight="bold", transform=heading.transAxes,
        )
        for axis, fft_id in zip(axes[:, eta_column], fft_ids):
            curves = [
                (observed_id, "#404040", "-", "Experimental data"),
                (GROWTH_RATE_ID, "#404040", "--", "Growth-rate optimal decisions"),
                (fft_id, "tab:blue", "-", "Row decision rule"),
            ]
            for profile_id, color, linestyle, label in curves:
                mean, lower, upper = profiles[profile_id]
                band_zorder = 3 if profile_id == fft_id else 1
                axis.fill_between(
                    etas, lower, upper, color=color, alpha=0.15, linewidth=0,
                    zorder=band_zorder,
                )
                axis.plot(
                    etas, mean, color=color, linestyle=linestyle, label=label,
                    zorder=band_zorder + 1,
                )

            axis.set_box_aspect(1)
            axis.set_yticks([0, 0.5, 1])
            axis.set_ylim(0, 1)
            axis.grid(axis="y", alpha=0.2)

        axes[0, eta_column].set_title(r"Accuracy: A function of $\eta$", fontsize=9)
        axes[-1, eta_column].set_xlabel(r"$\eta$")
        axes[-1, eta_column].set_xlim(-1, 5)

        accuracy_column = eta_column + 1
        fft_scores = scatter_scores[column]
        for axis, fft_id in zip(axes[:, accuracy_column], fft_ids):
            axis.axhline(0.5, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
            axis.axvline(0.5, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
            other_scores = [scores for other_id, scores in fft_scores.items() if other_id != fft_id]
            axis.scatter(
                *np.concatenate(other_scores).T,
                color="#a6a6a6", s=9, alpha=0.45, linewidths=0,
            )
            axis.scatter(
                *fft_scores[fft_id].T, color="tab:blue", s=12, alpha=0.8,
                linewidths=0, zorder=3,
            )
            axis.set_box_aspect(1)
            axis.grid(alpha=0.2)

        axes[0, accuracy_column].set_title(
            "Accuracy: experimental data\nvs growth rate optimality", fontsize=9,
        )
        axes[-1, accuracy_column].set_xlabel("Accuracy against\nexperimental data")
        axes[-1, accuracy_column].set_xticks(accuracy_ticks)
        axes[-1, accuracy_column].set_yticks(accuracy_ticks)
        axes[-1, accuracy_column].set_xlim(accuracy_limits)
        axes[-1, accuracy_column].set_ylim(accuracy_limits)
        axes[len(FFT_PAIRS) // 2, accuracy_column].set_ylabel(
            "Accuracy against growth-rate optimality"
        )

    row_names = [FFT.FFT_registry[fft_id].name for fft_id, _ in FFT_PAIRS]
    for axis, name in zip(axes[:, 0], row_names):
        axis.set_ylabel(
            fill(name, width=22), rotation=0, ha="right", va="center",
            fontsize=9, labelpad=14,
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    setup_logging(args.loglevel)
    figures = set(args.figs) if args.figs is not None else {"2", "3", "4"}
    invalid_figures = figures - {"2", "3", "4"}
    if invalid_figures:
        raise ValueError(f"Invalid figure numbers: {invalid_figures}. Choose from 2, 3, and 4.")

    config = read_config_file(args.config)
    config["run_id"] = setup_run_id(args.run_id)
    remote_drive = read_dotenv()["REMOTE_DRIVE"]
    setup_output_folders(remote_drive, config["run_id"])
    save_config(args.config, remote_drive, config["run_id"])

    run_directory = Path(remote_drive) / config["run_id"]
    create_cues_ffts(str(run_directory))
    experiments = run_experiments(config)

    scores_by_dynamic = {}
    if "3" in figures:
        for experiment, observed_id in zip(experiments, OBSERVED_CHOICES):
            fft_ids = [fft.id for fft in experiment.ffts] + [observed_id]
            scores_by_dynamic[experiment.dynamic] = growth_rate_accuracies(experiment, fft_ids, RUN)

    if "2" in figures:
        path = run_directory / "4-visualizations" / "fig2.png"
        save_accuracy_figure(experiments, path)
        logging.info("Saved %s", path)
    if "3" in figures:
        path = run_directory / "3-analysis" / "accuracy-table.csv"
        save_accuracy_table(experiments, scores_by_dynamic, path)
        logging.info("Saved %s", path)
    if "4" in figures:
        path = run_directory / "4-visualizations" / "fig4.png"
        save_eta_figure(experiments, path)
        logging.info("Saved %s", path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
