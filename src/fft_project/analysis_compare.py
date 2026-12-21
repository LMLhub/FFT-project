
import logging
import numpy as np
from fft_project.cue_features import expected_isoelastic_utility
import random
import yaml
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fft_project.decision_class import FFT
from fft_project.experiment_class import Experiment

logger = logging.getLogger(__name__)

GAMBLE_COLUMNS = [
    "gamma_left_up",
    "gamma_left_down",
    "gamma_right_up",
    "gamma_right_down",
]


def run_dynamic_experiment(
    dynamic,
    gamble_data,
    experimental_results,
    fft_ids,
    random_seed=42,
    wealth_update="data",
):
    """
    Run a collection of registered FFTs and append participant observations.

    Return the combined results, the FFT IDs including the experimental result
    ID, and that experimental result ID. FFT registration remains the caller's
    responsibility so this helper can be reused with different registries.
    """
    import pandas as pd

    suffix = "a" if dynamic == "additive" else "m"
    fft_ids = list(fft_ids)
    experiment = Experiment(
        id=f"exp_participant_{suffix}",
        name="Participant-level comparison",
        dynamic=dynamic,
        description="Compare FFT and experimental results by participant.",
        gamble_data=gamble_data,
        ffts=[FFT.FFT_registry[fft_id] for fft_id in fft_ids],
    )
    results = experiment.run_experiment(
        wealth_update=wealth_update,
        random_seed=random_seed,
    )

    participant_result_id = f"experiment_{suffix}"
    results = pd.concat([results, experimental_results], axis=1)
    return results, fft_ids + [participant_result_id], participant_result_id

def eta_choice(
    eta,
    dynamic,
    wealth,
    x_left_up,
    x_left_down,
    x_right_up,
    x_right_down,
    rng=None,
    *,
    randomize_ties=True,
):
    """Choose higher expected utility. Return None on ties when scoring expected agreement."""
    #If wealth is less than 0 and dynamics is additive, reset wealth to 1000:
    if wealth + np.min([x_left_up,x_left_down,x_right_up,x_right_down]) <= 0 and dynamic == "additive":
        wealth = 1000

    left_utility = expected_isoelastic_utility(
        x_left_up,
        x_left_down,
        x_right_up,
        x_right_down,
        wealth,
        dynamic,
        eta,
    )
    right_utility = expected_isoelastic_utility(
        x_right_up,
        x_right_down,
        x_left_up,
        x_left_down,
        wealth,
        dynamic,
        eta,
    )

    if left_utility > right_utility:
        return "left"
    if right_utility > left_utility:
        return "right"
    if left_utility == right_utility:
        if not randomize_ties:
            return None
        return (rng if rng is not None else random).choice(["left", "right"])

    logger.error("Utility couldn't be calculated")
    raise ValueError("Utility couldn't be calculated")


def match_eta(
    eta,
    choice, #Reference choice to which EUT is compared
    dynamic, # additive or multiplicative
    wealth, # Wealth before gamble is chosen and realised
    x_left_up, 
    x_left_down,
    x_right_up,
    x_right_down,
    rng=None,
):
    """
    Compare a given choice with the choice implied by EUT for eta.
    Returns 1 for a match and 0 otherwise.
    """
    eta_side = eta_choice(
        eta,
        dynamic,
        wealth,
        x_left_up,
        x_left_down,
        x_right_up,
        x_right_down,
        rng,
    )
    return int(choice == eta_side)


def _validate_gamble_data(gamble_data):
    # Checks if gamma values exists in gamble data
    missing_columns = [column for column in GAMBLE_COLUMNS if column not in gamble_data.columns]
    if missing_columns:
        logger.error(f"Gamble data is missing required columns: {missing_columns}")
        raise ValueError(f"Gamble data is missing required columns: {missing_columns}")


def _latest_run(results, fft_id):
    # If no run value is given,
    # this function finds the last experimental run and returns it.
    
    # Checks if runs are in the results
    if not hasattr(results.columns, "names") or "run" not in results.columns.names:
        logger.error("results must have MultiIndex columns with a 'run' level.")
        raise ValueError("results must have MultiIndex columns with a 'run' level.")

    fft_columns = results.loc[:, results.columns.get_level_values("fft_id") == fft_id]
    
    # Checks if fft_id is in the results columns
    if fft_columns.empty:
        logger.error(f"No results found for fft_id '{fft_id}'.")
        raise ValueError(f"No results found for fft_id '{fft_id}'.")

    #Return last run
    return max(fft_columns.columns.get_level_values("run"))

def _result_series(results, fft_id, run, metric):
    # Retrieve the relevant data from the results data
    column = (fft_id, run, metric)
    if column not in results.columns:
        logger.error(f"Result column {column} not found.")
        raise ValueError(f"Result column {column} not found.")

    return results[column]


def match_eta_data(gamble_data, choices, wealth, eta, dynamic, rng=None):
    """
    Calculate eta match values for a full data set of gambles.
    choices and wealth should have the same order as gamble_data.
    """
    _validate_gamble_data(gamble_data)
    
    choices = list(choices)
    wealth = list(wealth)

    # Check that different data series has the same length
    if len(gamble_data) != len(choices) or len(gamble_data) != len(wealth):
        logger.error(f"gamble_data ({len(gamble_data)}), choices ({len(choices)}), and wealth ({len(wealth)}) must have the same length.")
        raise ValueError(f"gamble_data ({len(gamble_data)}), choices ({len(choices)}), and wealth ({len(wealth)}) must have the same length.")

    # Set random seed if no seed is provided:
    if rng is None:
        rng = np.random

    # Initialise list of matches between EUT(eta) and choices
    matches = []

    # Calculate the choice for each gamble given eta
    for (_, gamble), choice, starting_wealth in zip(
        gamble_data.iterrows(),
        choices,
        wealth,
    ):
        # Calculate match for each row and append it to matches
        matches.append(
            match_eta(
                eta,
                choice,
                dynamic,
                starting_wealth,
                gamble["gamma_left_up"],
                gamble["gamma_left_down"],
                gamble["gamma_right_up"],
                gamble["gamma_right_down"],
                rng,
            )
        )
        rng.choice(["up", "down"])

    return matches


def match_etas_data(gamble_data, choices, wealth, etas, dynamic, random_seed=None):
    """
    Calculate eta accuracies for a list of eta values.
    Returns two lists: eta values and their accuracies.
    """
    #Initialise the list of accuracies for each eta
    accuracies = []

    #For each value of eta, find the matches and calculate the accuracy
    for eta in etas:
        if random_seed is None:
            rng = np.random
        else:
            rng = np.random.RandomState(random_seed)

        matches = match_eta_data(gamble_data, choices, wealth, eta, dynamic, rng)
        if len(matches) == 0:
            raise ValueError("Cannot calculate eta matches for empty data.")
        accuracies.append(sum(matches) / len(matches))

    return list(etas), accuracies


def etas_compare(gamble_data, results, etas, fft_id, dynamic, runs=None, random_seed=None):
    """
    Compare stored FFT decisions with deterministic EUT decisions for a list of etas.
    The wealth used for the eta decision is the stored wealth_pre for
    the selected fft_id and run.
    """
    _validate_gamble_data(gamble_data)

    # Get the latest run if no run is given
    if runs is None:
        runs = _latest_run(results, fft_id)

    # Get the reference choices and wealth data from the experiment
    choices = _result_series(results, fft_id, runs, "selected_side")
    wealth = _result_series(results, fft_id, runs, "wealth_pre")

    # Calculate the match accuracy for each eta.
    etas, accuracies = match_etas_data(gamble_data, choices, wealth, etas, dynamic, random_seed)
    
    return etas, accuracies


def etas_compare_by_participant(
    gamble_data,
    results,
    etas,
    fft_id,
    dynamic,
    runs=None,
    random_seed=None,
):
    """Return mean, 25th-, and 75th-percentile eta accuracy by participant."""
    if "participant_id" not in gamble_data.columns:
        raise ValueError(
            "gamble_data must contain 'participant_id' for participant-level accuracy."
        )

    if runs is None:
        runs = _latest_run(results, fft_id)

    choices = _result_series(results, fft_id, runs, "selected_side")
    wealth = _result_series(results, fft_id, runs, "wealth_pre")
    participant_ids = gamble_data["participant_id"]
    participants = participant_ids.dropna().unique()
    if len(participants) == 0:
        raise ValueError("Cannot calculate participant accuracy without participant IDs.")

    participant_accuracies = []
    for participant_id in participants:
        participant_mask = participant_ids == participant_id
        _, accuracies = match_etas_data(
            gamble_data.loc[participant_mask],
            choices.loc[participant_mask],
            wealth.loc[participant_mask],
            etas,
            dynamic,
            random_seed,
        )
        participant_accuracies.append(accuracies)

    participant_accuracies = np.asarray(participant_accuracies, dtype=float)
    return (
        list(etas),
        participant_accuracies.mean(axis=0),
        np.percentile(participant_accuracies, 25, axis=0),
        np.percentile(participant_accuracies, 75, axis=0),
    )


def participant_eta_profiles(
    gamble_data, results, fft_ids, etas, dynamic, run=1, random_seed=None,
    half_credit_for_random=False
):
    """Return participant mean and quartile curves, excluding missing choices.

    With half_credit_for_random, FFT fallbacks and EUT ties each earn 0.5
    regardless of the seed. Otherwise score the realised choices.
    """
    import pandas as pd

    _validate_gamble_data(gamble_data)
    participant_ids = gamble_data["participant_id"].to_numpy()
    if not gamble_data["participant_id"].notna().any():
        raise ValueError("Cannot calculate participant accuracy without participant IDs.")

    payoffs = gamble_data[GAMBLE_COLUMNS].to_numpy()
    etas = tuple(etas)
    rng = random.Random(random_seed)
    decisions_by_wealth = []
    profiles = {}
    for fft_id in dict.fromkeys(fft_ids):
        wealth = _result_series(results, fft_id, run, "wealth_pre").loc[gamble_data.index]
        choices = _result_series(results, fft_id, run, "selected_side").loc[gamble_data.index]

        # Under observed wealth, all decision rules share the same EUT choices.
        for cached_wealth, eta_decisions in decisions_by_wealth:
            if wealth.equals(cached_wealth):
                break
        else:
            trials = list(zip(wealth, payoffs))
            eta_decisions = np.array([
                [eta_choice(eta, dynamic, starting_wealth, *trial, rng=rng,
                            randomize_ties=not half_credit_for_random)
                 for starting_wealth, trial in trials]
                for eta in etas
            ]).T
            decisions_by_wealth.append((wealth, eta_decisions))

        # Rows are trials and columns are eta values. A tie is an independent
        # fair draw, whereas an absent participant response must be excluded.
        sides = choices.to_numpy(dtype=str, na_value="")
        matches = (eta_decisions == sides[:, None]).astype(float)
        if half_credit_for_random:
            fallback = Experiment.random_choices(results, fft_id, run).loc[gamble_data.index]
            matches[fallback.to_numpy(dtype=bool), :] = 0.5
            matches[pd.isna(eta_decisions)] = 0.5
        matches[choices.isna().to_numpy(), :] = np.nan
        participant_accuracies = pd.DataFrame(matches).groupby(participant_ids).mean()
        lower, upper = np.nanpercentile(participant_accuracies, [25, 75], axis=0)
        profiles[fft_id] = (participant_accuracies.mean().to_numpy(), lower, upper)

    return profiles


def eta_match(gamble_data, results, fft_id, runs=None, eta_values=None, dynamic="additive", random_seed=None):
    """
    Backwards-compatible wrapper for comparing one FFT to a list of eta values.
    """
    if eta_values is None:
        eta_values = np.arange(-2, 5, 0.25)

    return etas_compare(
        gamble_data,
        results,
        eta_values,
        fft_id,
        dynamic,
        runs=runs,
        random_seed=random_seed,
    )


def plot_etas_compare(
    gamble_data,
    results,
    fft_names,
    etas,
    dynamic,
    ax=None,
    runs=1,
    random_seed=None,
    title=None,
):
    """
    Plot mean participant eta-match accuracies for a list of FFT ids.

    The shaded interval spans the 25th to 75th percentile of participant
    accuracies at each eta value.

    This is the reusable version of each subplot loop in eta-visual-test.py.
    Pass an existing matplotlib axis to draw into a subplot, or omit ax to create
    a standalone figure and axis.
    """
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()

    for fft_name in fft_names:
        etas_result, fft_accuracy, lower_accuracy, upper_accuracy = (
            etas_compare_by_participant(
                gamble_data,
                results,
                etas,
                fft_name,
                dynamic,
                runs=runs,
                random_seed=random_seed,
            )
        )
        
        if "experiment" in fft_name:
            plot_name = "Experimental data"
            style = "--"
        else:
            plot_name = fft_name
            style = "-"
            
        line, = ax.plot(
            etas_result,
            fft_accuracy,
            label=plot_name,
            linestyle=style,
        )
        ax.fill_between(
            etas_result,
            lower_accuracy,
            upper_accuracy,
            color=line.get_color(),
            alpha=0.15,
            linewidth=0,
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8,
    )
    ax.set_xlabel("Eta")
    ax.set_ylabel("Mean participant accuracy")

    ax.set_title(title or f"{dynamic.capitalize()} dynamics")

    return ax

def average_chosen_expected_gamma(results, fft_id, runs=None):
    """
    Return the average chosen_expected_gamma for a given FFT and run.

    If runs is None, use the latest run available for the FFT.
    """
    if runs is None:
        runs = _latest_run(results, fft_id)

    chosen_expected_gamma = _result_series(
        results,
        fft_id,
        runs,
        "chosen_expected_gamma",
    )

    return chosen_expected_gamma.mean()


def accuracy_against_reference(results, fft_id, reference_id="fft_gr", runs=None):
    """
    Return the decision accuracy of one FFT against a reference FFT.

    If runs is None, use the latest run available for fft_id.
    """
    if runs is None:
        runs = _latest_run(results, fft_id)

    fft_decisions = _result_series(results, fft_id, runs, "selected_side")
    reference_decisions = _result_series(results, reference_id, runs, "selected_side")

    if len(fft_decisions) != len(reference_decisions):
        raise ValueError("FFT decisions and reference decisions must have the same length.")

    return (fft_decisions == reference_decisions).mean()


def plot_accuracy_gamma_scatter(
    results,
    fft_ids=None,
    reference_id="fft_gr",
    runs=None,
    ax=None,
    title=None,
):
    """
    Scatter plot FFT accuracy against a reference and average chosen expected gamma.

    x-axis: accuracy against reference_id.
    y-axis: average chosen_expected_gamma.
    """
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()

    if fft_ids is None:
        fft_ids = list(dict.fromkeys(results.columns.get_level_values("fft_id")))

    if "experiment" in reference_id:
        reference_name = "Experimental data"
    else:
        reference_name = FFT.FFT_registry.get(reference_id, {}).get("name", reference_id)

    for fft_id in fft_ids:
        run = _latest_run(results, fft_id) if runs is None else runs
        accuracy = accuracy_against_reference(results, fft_id, reference_id, run)
        avg_gamma = average_chosen_expected_gamma(results, fft_id, run)

        if "experiment" in fft_id:
            plot_name = "Experimental data"
        else:
            plot_name = FFT.FFT_registry.get(fft_id, {}).get("name", fft_id)

        ax.scatter(accuracy, avg_gamma)

        if accuracy > 0.8:
            label_offset = (-6, 0)
            horizontal_alignment = "right"
            vertical_alignment = "center"
        elif plot_name == "Positive fractal signs then avoid the worst":
            plot_name = "Positive fractal signs\nthen avoid the worst"
            label_offset = (6, 0)
            horizontal_alignment = "left"
            vertical_alignment = "bottom"
        else:
            label_offset = (6, 0)
            horizontal_alignment = "left"
            vertical_alignment = "center"

        ax.annotate(
            plot_name,
            (accuracy, avg_gamma),
            xytext=label_offset,
            textcoords="offset points",
            va=vertical_alignment,
            ha=horizontal_alignment,
        )

    ax.set_xlabel(f"Accuracy against {reference_name}")
    ax.set_ylabel("Time-average growth rate")
    ax.set_title(title or "Accuracy vs time-average growth rate")

    return ax


def plot_participant_accuracy_gamma_scatter(
    results,
    fft_ids,
    participant_result_id,
    reference_id,
    ax=None,
    title=None,
    runs=1,
    ):
    """
    Plot accuracy and average chosen growth rate separately by participant.

    Each point represents one participant/FFT combination. FFTs retain a
    consistent colour, and the observed participant IDs are read from the
    participant result columns.
    """
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
    else:
        import matplotlib.pyplot as plt

    participant_ids = results[
        (participant_result_id, runs, "participant_id")
    ]
    participants = participant_ids.dropna().unique()
    colours = plt.get_cmap("tab10")

    for fft_number, fft_id in enumerate(fft_ids):
        for participant_number, participant_id in enumerate(participants):
            participant_results = results.loc[
                participant_ids == participant_id
            ]
            accuracy = accuracy_against_reference(
                participant_results,
                fft_id,
                reference_id,
                runs=runs,
            )
            average_gamma = average_chosen_expected_gamma(
                participant_results,
                fft_id,
                runs=runs,
            )
            ax.scatter(
                accuracy,
                average_gamma,
                color=colours(fft_number % 10),
                marker=".",
                alpha=0.75,
                label=fft_id if participant_number == 0 else None,
            )

    ax.set_xlabel(f"Accuracy against {reference_id}")
    ax.set_ylabel("Time-average growth rate")
    ax.set_title(title or "Participant accuracy vs time-average growth rate")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=7,
        ncol=2,
    )

    return ax


def participant_accuracy_coordinates(
    results, fft_ids, participant_result_id, x_reference_id, y_reference_id, runs=1
):
    """Return an (x, y) agreement array per FFT, in order of first participant appearance.

    Pass an Experiment for expected agreement or a results DataFrame for
    realised agreement. Each axis uses trials with both choices. A participant with
    no comparable trials on that axis gets NaN.
    """
    if isinstance(results, Experiment):
        # Workstream 1 uses the same scoring as the accuracy table.
        experiment = results
        coordinates = {}
        for fft_id in fft_ids:
            x = experiment.accuracy(fft_id, x_reference_id, runs, half_credit_for_random=True)
            y = experiment.accuracy(fft_id, y_reference_id, runs, half_credit_for_random=True)
            coordinates[fft_id] = np.column_stack((x, y))
        return coordinates

    # Older callers supply only a results dataframe and score realised choices.
    participant_ids = results[(participant_result_id, runs, "participant_id")]
    participant_order = participant_ids.dropna().unique()

    # Retrieve the reference choices for the same run on both axes.
    x_choices = _result_series(results, x_reference_id, runs, "selected_side")
    y_choices = _result_series(results, y_reference_id, runs, "selected_side")

    def agreement_by_participant(choices, reference):
        """Return the fraction of matching choices for each participant, excluding trials where either choice is missing."""
        both_answered = choices.notna() & reference.notna()
        matches = (choices == reference).where(both_answered)
        agreement = matches.groupby(participant_ids, sort=False).mean()
        return agreement.reindex(participant_order).to_numpy(dtype=float, na_value=np.nan)

    coordinates = {}

    # For each FFT, calculate the agreement with both reference choices and store the coordinates.
    for fft_id in fft_ids:
        choices = _result_series(results, fft_id, runs, "selected_side")
        x = agreement_by_participant(choices, x_choices)
        y = agreement_by_participant(choices, y_choices)
        coordinates[fft_id] = np.column_stack((x, y))

    # Return the coordinates dictionary, where each key is an FFT ID and the value is a 2D array of (x, y) agreement coordinates for each participant.
    return coordinates

def eta_figure_layout(experiments, row_count):
    """Create one row per rule, with an eta plot and a scatter plot per dynamic."""
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(11, 2.25 * row_count), layout="constrained")

    # The top row holds the two headings. Grid column 2 is a gap between dynamics.
    grid = figure.add_gridspec(
        row_count + 1, 5,
        height_ratios=[0.18] + [1] * row_count,
        width_ratios=[1, 1, 0.18, 1, 1],
    )

    def make_column(grid_column):
        # Share the scale down the column and show x labels only on the last row.
        axes = []
        first_axis = None
        for row in range(1, row_count + 1):
            axis = figure.add_subplot(grid[row, grid_column], sharex=first_axis, sharey=first_axis)
            if row == 1:
                first_axis = axis
            if row < row_count:
                axis.tick_params(labelbottom=False)
            axis.set_box_aspect(1)
            axes.append(axis)
        return axes

    columns = []
    for experiment, first_column in zip(experiments, (0, 3)):
        eta_axes = make_column(first_column)
        scatter_axes = make_column(first_column + 1)
        columns.append((eta_axes, scatter_axes))

        # One heading spans both columns for this dynamic.
        heading = figure.add_subplot(grid[0, first_column:first_column + 2])
        heading.set_axis_off()
        heading.text(0.5, 0.5, experiment.dynamic.capitalize(), ha="center",
                     va="center", fontweight="bold", transform=heading.transAxes)

    return figure, columns


def plot_eta_profiles(axis, etas, profiles, observed_id, fft_id, growth_rate_id):
    """Compare three sets of choices with EUT agents over the same eta range."""
    # The line is mean agreement across participants. The shaded band spans
    # the 25th to 75th percentiles of participant agreement at each eta.
    curves = [
        (observed_id, "#404040", "-", "Experimental data"),
        (growth_rate_id, "#404040", "--", "Growth-rate optimal decisions"),
        (fft_id, "tab:blue", "-", "Row decision rule"),
    ]
    for profile_id, color, linestyle, label in curves:
        mean, lower, upper = profiles[profile_id]
        # Draw this row's rule above the two reference curves.
        band_order = 3 if profile_id == fft_id else 1
        axis.fill_between(etas, lower, upper, color=color, alpha=0.15, linewidth=0,
                          zorder=band_order)
        axis.plot(etas, mean, color=color, linestyle=linestyle, label=label,
                  zorder=band_order + 1)

    axis.set_yticks([0, 0.5, 1])
    axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=0.2)


def plot_participant_agreement(axis, coordinates, fft_id):
    """Highlight one rule's participants in blue against the other rules in grey."""
    # Each point is one participant. The dashed lines mark 50% agreement.
    axis.axhline(0.5, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
    axis.axvline(0.5, color="#666666", linestyle="--", linewidth=0.8, zorder=0)

    other_rules = []
    for rule_id, scores in coordinates.items():
        if rule_id != fft_id:
            other_rules.append(scores)

    if other_rules:
        background = np.concatenate(other_rules)
        axis.scatter(background[:, 0], background[:, 1], color="#a6a6a6",
                     s=9, alpha=0.45, linewidths=0)

    participant_agreement = coordinates[fft_id][:, 0]
    growth_agreement = coordinates[fft_id][:, 1]
    axis.scatter(participant_agreement, growth_agreement, color="tab:blue",
                 s=12, alpha=0.8, linewidths=0, zorder=3)
    axis.grid(alpha=0.2)


def set_scatter_scale(columns, all_scores):
    """Use the same limits on both axes for every rule and both dynamics."""
    # Include the 50% reference lines and leave a small margin around the dots.
    scores = np.concatenate(all_scores)
    lower = min(np.nanmin(scores), 0.5)
    upper = max(np.nanmax(scores), 0.5)
    padding = max(0.005, 0.01 * (upper - lower))
    limits = (max(0, lower - padding), min(1, upper + padding))

    # Place ticks every ten percentage points inside the visible range.
    first_tick = int(np.ceil(10 * limits[0]))
    last_tick = int(np.floor(10 * limits[1]))
    ticks = np.arange(first_tick, last_tick + 1) / 10

    for _, scatter_axes in columns:
        # All rows share axes, so setting the bottom panel updates the column.
        bottom = scatter_axes[-1]
        bottom.set_xticks(ticks)
        bottom.set_yticks(ticks)
        bottom.set_xlim(limits)
        bottom.set_ylim(limits)


def plot_participant_accuracy_comparison(
    results,
    fft_ids,
    participant_result_id,
    x_reference_id,
    y_reference_id,
    ax=None,
    title=None,
    runs=1,
    x_label=None,
    y_label=None,
    aggregate = False,
    ):
    """Plot agreement with two reference strategies for every participant/FFT.

    Parameters
    ----------
    results : Experiment or pandas.DataFrame
        An Experiment scores random fallbacks with half credit. A dataframe
        keeps the legacy realised-choice comparison.
        Trial results with column keys (strategy_id, run_number, field).
        Each plotted strategy and reference must have a "selected_side" field.
    fft_ids : iterable of str
        IDs of the strategies to plot. Each strategy uses a consistent colour.
    participant_result_id : str
        Column-group key for the experimental participant data, typically
        "experiment_a" (additive) or "experiment_m" (multiplicative), as returned
        by run_dynamic_experiment. This is not an individual participant ID:
        results[(participant_result_id, runs, "participant_id")] contains the
        individual IDs used to group trial rows.
    x_reference_id : str
        Strategy ID whose selected sides are compared with each plotted
        strategy to calculate x-axis agreement.
    y_reference_id : str
        Strategy ID whose selected sides are compared with each plotted
        strategy to calculate y-axis agreement.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If omitted, create a new figure and axes.
    title : str, optional
        Plot title. Defaults to "Participant accuracy comparison".
    runs : int, default 1
        Run number in the results column keys; runs are not averaged.
    x_label : str, optional
        X-axis label. Defaults to "Accuracy against {x_reference_id}".
    y_label : str, optional
        Y-axis label. Defaults to "Accuracy against {y_reference_id}".
    aggregate: boolean, optional
        If true, scatter is for aggregate results instead of individual level
    
    Returns
    -------
    matplotlib.axes.Axes
        Axes containing one point per participant and plotted strategy.
        Each coordinate is the fraction of matching selected sides, excluding
        rows where either choice is missing for that reference comparison.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    coordinates = participant_accuracy_coordinates(
        results, fft_ids, participant_result_id, x_reference_id, y_reference_id, runs
    )
    colours = plt.get_cmap("tab10")
    for number, (fft_id, scores) in enumerate(coordinates.items()):
        if aggregate:
            scores = np.nanmean(scores, axis=0, keepdims=True)
        ax.scatter(
            scores[:, 0], scores[:, 1], color=colours(number % 10),
            marker="+" if aggregate else ".", s=50 if aggregate else None,
            alpha=1 if aggregate else 0.75, label=fft_id,
        )

    ax.set_xlabel(x_label or f"Accuracy against {x_reference_id}")
    ax.set_ylabel(y_label or f"Accuracy against {y_reference_id}")
    ax.set_title(title or "Participant accuracy comparison")
    if aggregate == False:
        ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=7,
        ncol=2,
        )
    return ax


def _rank_cutoff_label(cutoff):
    labels = {
        1: "1st",
        2: "1st or 2nd",
        3: "1st, 2nd or 3rd",
    }
    return labels.get(cutoff, f"Top {cutoff}")


def participant_rank_statistics(
    results,
    fft_ids,
    participant_result_id,
    rank_cutoffs=(1, 2, 3),
    runs=1,
):
    """
    Calculate FFT prevalence and accuracy within participant-level rankings.

    Ranking is based on agreement with each participant's experimental choices.
    Tied FFTs split the available rank slots evenly. Fractions are normalized
    within each cutoff and therefore sum to one.
    """
    import pandas as pd

    fft_ids = list(fft_ids)
    rank_cutoffs = tuple(sorted(set(rank_cutoffs)))
    if not rank_cutoffs or rank_cutoffs[0] < 1:
        raise ValueError("rank_cutoffs must contain positive integers")

    credits = {
        cutoff: pd.Series(0.0, index=fft_ids) for cutoff in rank_cutoffs
    }
    accuracy_sums = {
        cutoff: pd.Series(0.0, index=fft_ids) for cutoff in rank_cutoffs
    }
    participant_ids = results[(participant_result_id, runs, "participant_id")]
    participant_count = 0

    for participant_id in participant_ids.dropna().unique():
        participant_results = results.loc[participant_ids == participant_id]
        reference_choices = participant_results[
            (participant_result_id, runs, "selected_side")
        ]
        participant_accuracies = {}
        for fft_id in fft_ids:
            fft_choices = participant_results[(fft_id, runs, "selected_side")]
            valid_rows = fft_choices.notna() & reference_choices.notna()
            participant_accuracies[fft_id] = (
                fft_choices[valid_rows] == reference_choices[valid_rows]
            ).mean()
        accuracies = pd.Series(participant_accuracies, dtype=float).dropna()
        if accuracies.empty:
            continue

        participant_count += 1
        accuracy_tiers = sorted(accuracies.unique(), reverse=True)
        for cutoff in rank_cutoffs:
            remaining_slots = min(float(cutoff), float(len(accuracies)))
            for accuracy_level in accuracy_tiers:
                tied_ffts = accuracies.index[
                    np.isclose(accuracies, accuracy_level)
                ]
                tier_slots = min(remaining_slots, float(len(tied_ffts)))
                tier_credit = tier_slots / len(tied_ffts)
                credits[cutoff].loc[tied_ffts] += tier_credit
                accuracy_sums[cutoff].loc[tied_ffts] += (
                    accuracies.loc[tied_ffts] * tier_credit
                )
                remaining_slots -= tier_slots
                if remaining_slots == 0:
                    break

    fractions = {}
    average_accuracies = {}
    first_cutoff = rank_cutoffs[0]
    for cutoff in rank_cutoffs:
        total_credit = credits[cutoff].sum()
        fractions[cutoff] = (
            credits[cutoff] / total_credit if total_credit else credits[cutoff].copy()
        )
        average_accuracies[cutoff] = accuracy_sums[cutoff].div(
            credits[cutoff].replace(0, np.nan)
        )

    stacking_order = fractions[first_cutoff].sort_values(
        ascending=False,
        kind="stable",
    ).index
    fractions = {
        cutoff: values.reindex(stacking_order)
        for cutoff, values in fractions.items()
    }

    return {
        "fft_ids": fft_ids,
        "rank_cutoffs": rank_cutoffs,
        "fractions": fractions,
        "average_accuracies": average_accuracies,
        "credits": credits,
        "participant_count": participant_count,
    }


def plot_participant_rank_fractions(
    rank_statistics,
    ax=None,
    title=None,
    width=0.9,
):
    """Plot normalized FFT shares as stacked bars for each rank cutoff."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    if ax is None:
        _, ax = plt.subplots()

    fft_ids = rank_statistics["fft_ids"]
    colours = plt.get_cmap("tab10")
    fft_colours = {
        fft_id: colours(fft_number % 10)
        for fft_number, fft_id in enumerate(fft_ids)
    }

    for cutoff in rank_statistics["rank_cutoffs"]:
        bottom = 0.0
        for fft_id, fraction in rank_statistics["fractions"][cutoff].items():
            ax.bar(
                _rank_cutoff_label(cutoff),
                fraction,
                bottom=bottom,
                color=fft_colours[fft_id],
                width=width,
            )
            bottom += fraction

    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of individuals")
    ax.set_title(title or "Participant FFT rankings")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(
        handles=[
            Patch(facecolor=fft_colours[fft_id], label=fft_id)
            for fft_id in fft_ids
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=7,
        ncol=2,
    )
    return ax


def plot_rank_fraction_accuracy(
    rank_statistics,
    ax=None,
    title=None,
    y_limits=(0.55, 0.80),
    x_label="Relative prevalence among individuals",
):
    """Plot rank prevalence against weighted participant accuracy for each FFT."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    if ax is None:
        _, ax = plt.subplots()

    fft_ids = rank_statistics["fft_ids"]
    rank_cutoffs = rank_statistics["rank_cutoffs"]
    marker_options = ("o", "s", "^", "D", "v", "P", "X")
    rank_markers = {
        cutoff: marker_options[number % len(marker_options)]
        for number, cutoff in enumerate(rank_cutoffs)
    }
    colours = plt.get_cmap("tab10")
    fft_colours = {
        fft_id: colours(fft_number % 10)
        for fft_number, fft_id in enumerate(fft_ids)
    }

    for cutoff in rank_cutoffs:
        for fft_id in fft_ids:
            accuracy = rank_statistics["average_accuracies"][cutoff].loc[fft_id]
            if np.isnan(accuracy):
                continue
            ax.scatter(
                rank_statistics["fractions"][cutoff].loc[fft_id],
                accuracy,
                color=fft_colours[fft_id],
                marker=rank_markers[cutoff],
                alpha=0.8,
            )

    for fft_id in fft_ids:
        points = [
            (
                rank_statistics["fractions"][cutoff].loc[fft_id],
                rank_statistics["average_accuracies"][cutoff].loc[fft_id],
            )
            for cutoff in rank_cutoffs
            if not np.isnan(
                rank_statistics["average_accuracies"][cutoff].loc[fft_id]
            )
        ]
        if len(points) > 1:
            x_values, y_values = zip(*points)
            ax.plot(
                x_values,
                y_values,
                color=fft_colours[fft_id],
                linewidth=1,
                alpha=0.6,
            )

    ax.set_xlim(left=0)
    ax.set_ylim(*y_limits)
    ax.set_box_aspect(1)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Average accuracy against experimental data")
    ax.set_title(title or "Rank prevalence vs participant accuracy")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    fft_legend = ax.legend(
        handles=[
            Patch(facecolor=fft_colours[fft_id], label=fft_id)
            for fft_id in fft_ids
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=7,
        ncol=2,
    )
    ax.add_artist(fft_legend)
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=rank_markers[cutoff],
                color="black",
                linestyle="None",
                label=_rank_cutoff_label(cutoff),
            )
            for cutoff in rank_cutoffs
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.43),
        fontsize=7,
        ncol=len(rank_cutoffs),
    )
    return ax

def growth_rate_accuracies(experiment, fft_ids, run_no):
    """Return unweighted and importance-weighted participant scores by FFT."""
    return {
        fft_id: (
            experiment.accuracy(fft_id, "fft_gr", run_no, half_credit_for_random=True),
            experiment.accuracy(fft_id, "fft_gr", run_no, importance_weighted=True,
                                half_credit_for_random=True),
        )
        for fft_id in fft_ids
    }


def accuracy_table(experiment, fft_ids, run_no, choice_name, *, growth_scores=None):
    if growth_scores is None:
        fft_ids = list(fft_ids)
        growth_scores = growth_rate_accuracies(experiment, fft_ids, run_no)

    results = []
    for fft_id in fft_ids:
        accuracies, accuracies_weighted = growth_scores[fft_id]
        acc_min = np.nanmin(accuracies)
        acc_max = np.nanmax(accuracies)
        acc_mean = np.nanmean(accuracies)

        wacc_min = np.nanmin(accuracies_weighted)
        wacc_max = np.nanmax(accuracies_weighted)
        wacc_mean = np.nanmean(accuracies_weighted)

        accuracies_choices = experiment.accuracy(
            fft_id, choice_name, run_no, half_credit_for_random=True
        )

        cacc_min = np.nanmin(accuracies_choices)
        cacc_max = np.nanmax(accuracies_choices)
        cacc_mean = np.nanmean(accuracies_choices)
                
        results.append([fft_id, acc_min, acc_max, acc_mean, wacc_min, wacc_max, wacc_mean, cacc_min, cacc_max, cacc_mean ])
    return results


