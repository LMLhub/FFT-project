"""Compare raw and SD-scaled logistic choices at three fixed wealth levels."""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fft_project.prepare_experimental_data import prepare_experimental_data
from fft_project.eta_estimation import GAMBLE_COLUMNS, _scaled_gap, _safe_wealth
from fft_project.simulation_gamble_data import all_valid_gambles

wealths = (100, 1000, 10000)
beta = 1.5
data = prepare_experimental_data(ROOT / "data/all_active_phase_data.csv")[0][0]
design = all_valid_gambles(np.unique(data[GAMBLE_COLUMNS]), exclude_nobrainer=True)
offers = design[GAMBLE_COLUMNS].to_numpy(float)
assert len(offers) == 126
pair = np.flatnonzero((offers == [-49, 440, 108.5, 210]).all(axis=1))[0]
ink = "#162d43"
colors = ["#b4431b", "#007973", "#5542aa"]
plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":ink,
                     "xtick.color":ink, "ytick.color":ink, "axes.edgecolor":"#bbc9d5"})


def style(ax):
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#e4ebf0")
    ax.axvline(0,color="#acbbc6",lw=1,ls="--")
    ax.tick_params(length=0,pad=5)


def plot(scaled):
    fig = plt.figure(figsize=(13,7.6))
    grid = fig.add_gridspec(3,2,left=.08,right=.97,top=.754,bottom=.14,hspace=.65,wspace=.24,width_ratios=[1,1.65])
    method = "SD-scaled" if scaled else "Unscaled"
    fig.text(.045,.93,f"{method} choice probabilities at three wealth levels",fontsize=21,weight="bold")
    fig.text(.046,.873,"Left gamble   -49 or +440       |       Right gamble   +108.5 or +210       |       Each outcome has a 50% chance",fontsize=13)
    fig.text(.08,.802,"Utility gap D",weight="bold",fontsize=14)
    ax = fig.add_subplot(grid[:,1])
    heading = r"Gap in standard deviations $D/\sigma_D$" if scaled else "All three wealth levels on the same curve"
    fig.text(ax.get_position().x0,.802,heading,weight="bold",fontsize=14)
    style(ax)
    limit = 3.5 if scaled else 3
    x = np.linspace(-limit,limit,901)
    ax.set(xlim=(-limit,limit),yticks=np.arange(0,1.01,.1),xlabel="Left advantage in standard deviations" if scaled else "Left advantage in log utility",ylabel="Probability of choosing left")
    ax.plot(x,expit(x*beta),color=ink,lw=3)
    offsets = [(52,75),(-92,38),(95,-38)] if scaled else [(-98,26),(106,54),(110,-46)]
    for j,w in enumerate(wealths):
        c = colors[j]
        working = _safe_wealth(design, np.full(len(design), w), "additive")
        assert np.all(working + offers.min(axis=1) > 0)
        print("Wealth resets:", np.count_nonzero(working != w))
        a,b,h,k = np.log1p(offers.T/working)
        gaps = (a+b-h-k)/2
        d = gaps[pair]
        scale = gaps.std() if scaled else 1
        z = (_scaled_gap(gaps) if scaled else gaps)[pair]
        p = expit(beta*z)
        print(method,w,d,scale,z,p)
        small = fig.add_subplot(grid[j,0])
        style(small)
        small.set(xlim=(-limit*scale,limit*scale),xticks=np.array([-2,0,2])*scale,yticks=[0,.5,1])
        small.xaxis.set_major_formatter("{x:.3g}")
        small.plot(x*scale,expit(beta*x),lw=2.4,color=c)
        title = f"Wealth {w:,}    D = {d:+.5f}"
        if scaled:
            title += rf"    $\sigma_D$ = {scale:.5f}"
        small.set_title(title,loc="left",fontsize=11,color=c,weight="bold")
        small.scatter(d,p,s=86,c=c,edgecolor="white",lw=1.3,zorder=5,clip_on=False)
        ax.scatter(z,p,s=155 if not scaled and j==1 else 76,c=c,edgecolor="white",lw=1.3,zorder=5,clip_on=False)
        value = f"{z:+.3f} SD" if scaled else f"{d:+.5f}"
        ax.annotate(f"Wealth {w:,}\n{value}    {p:.2%}",(z,p),xytext=offsets[j],textcoords="offset points",ha="center",va="center",color=c,weight="bold",arrowprops=dict(arrowstyle="-",color=c,shrinkB=6),bbox=dict(fc="white",ec="none",pad=1.5))
    note = (rf"SD across {len(offers)} pairs. Wealth resets to 1,000 for each pair with a possible nonpositive outcome."
            if scaled else r"$P(L)=1/(1+e^{-1.5D})$     The markers for 1,000 and 10,000 nearly overlap.")
    fig.text(.08,.038,r"Log utility ($\eta=1$)      $\beta=1.5$      "+note,fontsize=11)
    path = ROOT / "figures" / ("sd_scaled_choice_by_wealth" if scaled else "unscaled_choice_by_wealth")
    path.parent.mkdir(exist_ok=True)
    for ext,dpi in [(".png",200),(".pdf",200),(".preview.png",70)]:
        fig.savefig(str(path)+ext,dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    plot(False)
    plot(True)

