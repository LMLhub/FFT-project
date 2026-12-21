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
    eta_figure_layout,
    plot_eta_profiles,
    plot_participant_agreement,
    set_scatter_scale,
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
    """Evaluate each rule once per dynamic and attach the observed choices to experiment outcomes."""

    # Load the experimental gamble data and the observed choices from the CSV file.
    gambles, observations = prepare_experimental_data(
        PROJECT_ROOT / "data" / "all_active_phase_data.csv"
    )

    # Load the settings for the gamble simulations from the config file.
    simulation = config["gamble_simulation"]
    experiments = []

    for column, dynamic in enumerate(DYNAMICS):

        #save suffix (a = additive, m = multiplicative).
        suffix = ("a", "m")[column]

        # retrieve gamble data from gambles.
        gamble_data = gambles[column]

        # save fractal values for current dynamic.
        fractals = simulation[("fractals_add", "fractals_mul")[column]]

        # Add fractal values, tolerance and dynamic as columns in the gamble data DataFrame.
        gamble_data["fractal_values"] = [fractals.copy() for _ in range(len(gamble_data))]
        gamble_data["tol_relative"] = 2
        gamble_data["dynamic"] = dynamic

        # get the FFT ids for the current dynamic and create an Experiment instance.
        fft_ids = [GROWTH_RATE_ID, *(pair[column] for pair in FFT_PAIRS)]
        experiment = Experiment(
            id=f"exp-{suffix}",
            name=f"{dynamic.capitalize()} experiment",
            dynamic=dynamic,
            description="Experiment using the experimental gamble data.",
            gamble_data=gamble_data,
            ffts=[FFT.FFT_registry[fft_id] for fft_id in fft_ids],
        )
        # Run the experiment with the observed wealth update and attach the observed choices to the results.
        results = experiment.run_experiment(wealth_update="data", random_seed=RANDOM_SEED)

        # Attach the observed choices from the CSV file to the experiment results DataFrame.
        experiment.results = pd.concat([results, observations[column]], axis=1)
        experiments.append(experiment)

    # Return the list of Experiment instances (one list item for each dynamic)
    return experiments


def save_accuracy_figure(experiments, path):
    """Generate and save a figure comparing the accuracy of FFTs against
    observed choices (x-axis) and against growth rate optimisation (y-axis)."""

    # Create figure with two subplots (one for each dynamic).
    figure, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True, sharey=True)

    # Loop through each dynamic and plot the accuracy comparison.
    for column, (axis, experiment) in enumerate(zip(axes, experiments)):

        #retrieve the fft id for the observed choices for the current dynamic.
        observed_id = OBSERVED_CHOICES[column]

        # Plot the accuracy comparison for the current dynamic.
        # Pass the experiment so the plot uses expected agreement.
        plot_participant_accuracy_comparison(
            experiment,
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

    # save the figure to the specified path with high resolution and tight bounding box.
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_accuracy_table(experiments, scores_by_dynamic, path):
    """Generate and save a CSV file containing the accuracy of FFTs against
    observed choices and growth rate optimisation.
    """

    columns = ["fft_id", "acc_min", "acc_max", "Accuracy against GRO", "wacc_min",
               "wacc_max", "Weighted Accuracy against GRO", "cacc_min", "cacc_max", "Accuracy against experimental choices"]
    tables = []

    for experiment, observed_id in zip(experiments, OBSERVED_CHOICES):
        fft_ids = [fft.id for fft in experiment.ffts] + [observed_id]
        rows = accuracy_table(
            experiment, fft_ids, RUN, observed_id,
            growth_scores=scores_by_dynamic[experiment.dynamic],
        )
        tables.append(pd.DataFrame(rows, columns=columns).assign(Dynamic=experiment.dynamic))

    # Concatenate and save.
    pd.concat(tables, ignore_index=True).round(2).to_csv(path, index=False)


def save_eta_figure(experiments, path):
    """Save Figure 4 comparing each decision rule under both dynamics.
    Figure 4 shows the eta profiles for each decision rule and the accuracy against data and growth-rate optimality for each participant.
    Each row corresponds to one decision rule, with the additive in column 0 and 1 and multiplicative in column 2 and 3."""

    # Define the range of eta values to evaluate in the eta profile (column 0 and 2)
    etas = np.linspace(-1, 5, 31)

    # Intialise the figure.
    figure, columns = eta_figure_layout(experiments, row_count=len(FFT_PAIRS))
    all_scores = []

    # For each dynamic and each decision rule, calculate participant agreement.
    for column in range(2):
        experiment = experiments[column]
        observed_id = OBSERVED_CHOICES[column]
        eta_axes, scatter_axes = columns[column]
        fft_ids = []

        # save the FFT ids for the current dynamic.
        for pair in FFT_PAIRS:
            fft_ids.append(pair[column])

        # Data for column 0 and 2.
        # Calculate the EUT agreement curves once per dynamic. Every row
        # reuses the same participant and growth-optimal reference curves.
        profiles = participant_eta_profiles(
            experiment.gamble_data,
            experiment.results,
            [observed_id, GROWTH_RATE_ID, *fft_ids],
            etas,
            experiment.dynamic,
            run=RUN,
            half_credit_for_random=True,
        )

        # Data for column 1 and 3.
        # Use the experiment's accuracy method for both axes so random
        # fallbacks receive the same half credit as in the table.
        coordinates = participant_accuracy_coordinates(
            results=experiment,
            fft_ids=fft_ids,
            participant_result_id=observed_id,
            x_reference_id=observed_id,
            y_reference_id=GROWTH_RATE_ID,
            runs=RUN,
        )
        all_scores.extend(coordinates.values())

        # Plot the eta profiles and participant agreement scatter plots for each
        # decision rule in the current dynamic.
        for row, fft_id in enumerate(fft_ids):
            plot_eta_profiles(
                eta_axes[row], etas, profiles, observed_id, fft_id, growth_rate_id=GROWTH_RATE_ID
            )
            plot_participant_agreement(scatter_axes[row], coordinates, fft_id)

            # Label each rule only once, on the far left of the figure.
            if column == 0:
                name = FFT.FFT_registry[fft_id].name
                eta_axes[row].set_ylabel(fill(name, width=22), rotation=0, ha="right",
                                         va="center", fontsize=9, labelpad=14)

        eta_axes[0].set_title(r"Accuracy: A function of $\eta$", fontsize=9)
        eta_axes[-1].set_xlabel(r"$\eta$")
        eta_axes[-1].set_xlim(etas[0], etas[-1])
        scatter_axes[0].set_title("Accuracy: experimental data\nvs growth rate optimality", fontsize=9)
        scatter_axes[-1].set_xlabel("Accuracy against\nexperimental data")
        middle_row = len(fft_ids) // 2
        scatter_axes[middle_row].set_ylabel("Accuracy against growth-rate optimality")

    # Set the same scatter scale for both dynamics, based on the combined participant agreement scores.
    # Both dynamics must be available before choosing the common scatter scale.
    set_scatter_scale(columns, all_scores)

    # All eta plots use the same three legend entries.
    additive_eta_axes, _ = columns[0]
    handles, labels = additive_eta_axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8)

    # Save the figure.
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    setup_logging(args.loglevel)
    figures = set(args.figs) if args.figs is not None else { "3", "4"}
    invalid_figures = figures - { "3", "4"}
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

    if "3" in figures:
        scores_by_dynamic = {}
        for experiment, observed_id in zip(experiments, OBSERVED_CHOICES):
            fft_ids = [fft.id for fft in experiment.ffts] + [observed_id]
            scores_by_dynamic[experiment.dynamic] = growth_rate_accuracies(experiment, fft_ids, RUN)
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
