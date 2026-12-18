"""Participant agreement with deterministic EUT and three logistic MAP estimates."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fft_project.eta_estimation import estimate_eta, make_points_gap, _safe_wealth, _BOUNDS

OUT = ROOT / "figures"
LOW, HIGH = -10, 10


def agreement_curve(gap, signs):
    # Positive wealth makes the points conversion sign-preserving. For two
    # equiprobable outcomes the riskier gamble can lose preference only once
    # as CRRA increases. Locate each switch instead of sampling a coarse grid.
    def agreement(eta):
        return (1 + np.mean(signs * np.sign(gap(eta)))) / 2

    ends = gap(LOW) * gap(HIGH)
    switches = [brentq(lambda e: gap(e)[j], LOW, HIGH) for j in np.flatnonzero(ends < 0)]
    edges = np.unique(np.round([LOW, *switches, HIGH], 11))
    levels = np.array([agreement(m) for m in (edges[1:] + edges[:-1]) / 2])
    return edges, levels, agreement


from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "data/all_active_phase_data.csv", sep="\t")
    ids = data.participant_id.unique()
    assert len(ids) == 58
    parser = argparse.ArgumentParser()
    parser.add_argument("--broad-beta", action="store_true")
    broad = parser.parse_args().broad_beta
    rows, curves = [], []
    stem = OUT / "participant_eut_agreement_all58_three_methods"
    if broad:
        stem = stem.with_name(stem.name + "_broad_beta")
    overview = Image.new("RGB", (3840, 7920), "white")
    with PdfPages(stem.with_suffix(".pdf")) as pdf:
        for page, start in enumerate(range(0, len(ids), 10)):
            fig = make_page(data, ids[start:start+10], rows, page, broad, curves)
            pdf.savefig(fig)
            fig.set_dpi(120)
            fig.canvas.draw()
            image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
            overview.paste(image, (1920*(page%2), 2640*(page//2)))
            plt.close(fig)
            print("Completed page", page+1, flush=True)
    overview.save(stem.with_suffix(".png"))
    overview.thumbnail((1200, 2475))
    overview.save(stem.with_suffix(".preview.png"))
    pd.concat(curves).to_csv(stem.with_suffix(".curves.csv"), index=False)
    summary = pd.DataFrame(rows)
    assert len(summary)==116 and not summary.duplicated(["participant","dynamic"]).any()
    summary.to_csv(stem.with_suffix(".csv"), index=False)
    print(summary.groupby("dynamic")[["trials","missed","excluded","points_beta_at_floor"]].sum())
    print(summary.points_eta.agg(["min","max"]))


def make_page(data, ids, rows, page, broad, curves):
    first = len(rows)
    limits = (-30., 30.) if broad else _BOUNDS[1]
    options = dict(n_starts=15, log_beta_bounds=limits,
                   priors={"log_beta_sd": 10.} if broad else None)
    fig = plt.figure(figsize=(16, 22))
    grid = fig.add_gridspec(5, 2, left=.065, right=.98, top=.91, bottom=.065,
                            hspace=.32, wspace=.17)
    fig.text(.045, .966, "Choice agreement with EUT by participant",
             fontsize=23, weight="bold", color="#172d41")
    if broad:
        fig.text(.56,.968,r"$\ln\beta$ prior SD 10    /    bounds $[-30,30]$", fontsize=13)
    fig.text(.95,.967,f"{page+1} / 6", ha="right", fontsize=15)
    fit_color, raw_color, sd_color = "#a42763", "#00755a", "#5936bf"
    colors = ["#126586", "#a34c10"]
    fig.legend(handles=[Line2D([], [], color=c, lw=2.5, label=name)
                        for c, name in zip(colors, ["Additive", "Multiplicative"])] +
               [Line2D([], [], color=fit_color, lw=1.8, ls="--", marker="o", label="Points-based MAP"),
                Line2D([], [], color=raw_color, lw=1.6, ls="-.", marker="D", label="Unscaled MAP"),
                Line2D([], [], color=sd_color, lw=1.6, ls=":", marker="s", label="SD-scaled MAP"),
                Line2D([], [], color="#7e8893", ls=":", label="50% agreement")],
               loc="upper left", bbox_to_anchor=(.038,.958), frameon=False, ncol=6, fontsize=11)
    panels = [cell.subgridspec(1, 2, wspace=.12) for cell in
              (grid[j // 2, j % 2] for j in range(len(ids)))]
    for code, dynamic in enumerate(["additive", "multiplicative"]):
        color = colors[code]
        for cell, pid in zip(panels, ids):
            ax = fig.add_subplot(cell[0, code])
            ax.set_box_aspect(1)
            ax.tick_params(labelleft=code == 0)
            trials = data.loc[(data.participant_id == pid) & (data.eta == code)]
            valid = trials.loc[~trials.no_response & trials.selected_side.isin(["left", "right"])]
            responded = len(valid)
            wealth = valid.wealth.to_numpy(float)
            choices = valid.selected_side.to_numpy()
            working = _safe_wealth(valid, wealth, dynamic)
            gap = make_points_gap(valid, wealth, dynamic)
            fit = estimate_eta(valid, choices, wealth, dynamic, method="map",
                               choice_rule="points", **options)
            assert fit["success"] and np.isfinite(fit["loglik"])
            eta = fit["eta"]
            raw = estimate_eta(valid, choices, wealth, dynamic, method="map",
                               choice_rule="unscaled", **options)
            assert raw["success"] and np.isfinite(raw["loglik"])
            raw_eta = raw["eta"]
            sd = estimate_eta(valid, choices, wealth, dynamic, method="map",
                              choice_rule="scaled", **options)
            assert sd["success"] and np.isfinite(sd["loglik"])
            sd_eta = sd["eta"]
            edges, levels, score = agreement_curve(gap, np.where(choices == "left", 1, -1))
            for x in np.linspace(LOW+.003, HIGH-.003, 401):
                j = np.searchsorted(edges, x)
                expected = levels[j-1]
                if np.isclose(x, edges[j], atol=1e-10, rtol=0):
                    expected = (expected + levels[j]) / 2
                assert np.isclose(score(x), expected), (pid, x, score(x), expected)
            grid_eta = np.arange(-300, 501) / 100
            curves.append(pd.DataFrame(dict(participant=pid, dynamic=dynamic, eta=grid_eta,
                          agreement=[score(x) for x in grid_eta], trials=len(valid))))
            rows.append(dict(participant=pid, dynamic=dynamic, trials=len(valid),
                             missed=len(trials)-responded, excluded=responded-len(valid), wealth_resets=sum(wealth != working),
                             points_eta=eta, points_beta=fit["beta"], points_beta_at_floor=np.isclose(np.log(fit["beta"]), limits[0]), points_agreement_at_fit=score(eta),
                             unscaled_eta=raw_eta, unscaled_beta=raw["beta"],
                             unscaled_agreement_at_fit=score(raw_eta),
                             unscaled_beta_at_floor=np.isclose(np.log(raw["beta"]), limits[0]),
                             sd_eta=sd_eta, sd_beta=sd["beta"], sd_agreement_at_fit=score(sd_eta),
                             sd_beta_at_floor=np.isclose(np.log(sd["beta"]), limits[0]),
                             highest_agreement=levels.max()))
            ax.set(xlim=(-3, 5), ylim=(.25, 1), xticks=np.arange(-3, 6),
                   yticks=[.25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.grid(color="#e4eaf0", linewidth=.7)
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["bottom","left"]].set_color("#c0ccd4")
            ax.tick_params(length=0, pad=4, labelsize=9, colors="#445566", labelbottom=True)
            ax.axhline(.5, color="#7e8893", ls=":", lw=1.3)
            ax.stairs(levels, edges, baseline=None, color=color, lw=2)
            for value, shade, style, marker, size, x in [
                    (eta, fit_color, "--", "o", 62, 0),
                    (raw_eta, raw_color, "-.", "D", 36, .345),
                    (sd_eta, sd_color, ":", "s", 19, .69)]:
                if -3 <= value <= 5:
                    ax.axvline(value, color=shade, ls=style, lw=1.5)
                    ax.scatter(value, score(value), c=shade, marker=marker, s=size,
                               edgecolor="white", linewidth=.7, zorder=5)
                else:
                    edge = -3 if value < -3 else 5
                    ax.scatter(edge, score(value), marker="<" if edge < 0 else ">",
                               color=shade, s=size, clip_on=False, zorder=5)
                ax.text(x, 1.035, f"\u03b7 {value:.2f}  {score(value):.1%}",
                        color=shade, transform=ax.transAxes, fontsize=8.5, weight="bold")
            ax.text(0, 1.125, f"{pid}   /   {dynamic.title()}", transform=ax.transAxes,
                    fontsize=12, weight="bold", color=color)
    fig.supxlabel("EUT agent's risk aversion \u03b7", y=.036, fontsize=15)
    fig.supylabel("Share of matching choices", x=.009, y=.49, fontsize=15)
    count = sum(r["points_beta_at_floor"] for r in rows[first:] if r["dynamic"] == "multiplicative")
    fig.text(.065,.009,"Additive trials use 1,000 points if starting wealth or any possible final wealth is zero or negative. Only missed responses are excluded.\n"
             f"Ties count as half a match. Triangles mark off-scale fits. {count} points-based multiplicative fits on this page reached the lower bound on \u03b2.",
             fontsize=11)
    fig.canvas.draw()
    for ax in fig.axes:
        box = ax.get_window_extent()
        assert np.isclose(box.height, box.width)
    return fig


if __name__ == "__main__":
    main()

