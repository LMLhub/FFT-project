"""Plot participant MAP estimates and within-participant changes by choice rule."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parents[2] / "figures"
parser = argparse.ArgumentParser()
parser.add_argument("--broad-beta", action="store_true")
broad = parser.parse_args().broad_beta
suffix = "_broad_beta" if broad else ""
# Read the same fits displayed in the matching-choice panels.
data = pd.read_csv(OUT / f"participant_eut_agreement_all58_three_methods{suffix}.csv")
methods = {"points": "Points-based", "unscaled": "Unscaled", "sd": "SD-scaled"}
ink = "#172d41"
plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#bbc9d5"})
values = {}
for key in methods:
    pair = data.pivot(index="participant", columns="dynamic", values=key+"_eta")
    assert pair.shape == (58, 2) and np.isfinite(pair.values).all()
    pair["difference"] = pair.multiplicative - pair.additive
    values[key] = pair
if not broad:
    pd.concat([v.add_prefix(k+"_") for k,v in values.items()],axis=1).to_csv(
        OUT / "participant_eta_paired.csv")


def draw(ax, x, bins, color, title, diff):
    counts, _, _ = ax.hist(x,bins=bins,color=color,edgecolor="white",linewidth=.6)
    assert counts.sum() == len(x)
    ax.set_xlim(bins[0],bins[-1])
    ax.set_xticks(np.arange(np.ceil(bins[0]), np.floor(bins[-1])+1))
    ax.tick_params(labelbottom=True, labelleft=True, length=0, pad=5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e0e7ed",lw=.8)
    ax.spines[["top","right"]].set_visible(False)
    ax.axvline(0,color=ink,lw=1.3)
    ax.axvline(x.mean(),color="#a32556",ls="--",lw=1.8)
    ax.set_title(title,loc="left",color=color,fontsize=13,weight="bold",pad=10)
    label = f"Mean {x.mean():.2f}"
    if diff:
        label += f"     |     Higher in multiplicative: {(x>0).sum()} of {len(x)}"
    ax.set_title(label,loc="right",fontsize=11,pad=10)


with PdfPages(OUT/("participant_eta_histograms"+suffix+".pdf")) as pdf:
    for diff in (False, True):
        fig,axes=plt.subplots(3,1 if diff else 2,figsize=(11 if diff else 13,10),
                              sharex=True, sharey=True,squeeze=False)
        fig.subplots_adjust(top=.812,bottom=.095,left=.093,right=.97,hspace=.52,wspace=.14)
        title = "Within-participant differences in η" if diff else "Participant η estimates by dynamic and method"
        fig.text(.055,.942,title,fontsize=21,weight="bold")
        desc = "Each difference is the multiplicative estimate minus the additive estimate for the same participant." if diff else "Each panel shows the MAP estimates for the same 58 participants."
        fig.text(.055,.904,desc,fontsize=12)
        settings = "     /     ln β prior SD 10, bounds [−30, 30]" if broad else ""
        fig.text(.055,.873,"Bin width 0.25     /     Solid line at zero     /     Dashed line at the mean"+settings,color="#526476")
        bins = np.arange(-2.25,5.26,.25) if diff else np.arange(-4.25,4.26,.25)
        sample = np.concatenate([v.difference.values if diff else v.iloc[:,:2].values.ravel()
                                 for v in values.values()])
        bins = np.arange(min(bins[0],np.floor(sample.min())), max(bins[-1],np.ceil(sample.max()))+.01,.25)
        for row,(key,name) in enumerate(methods.items()):
            t = values[key]
            if diff:
                draw(axes[row,0],t.difference,bins,"#554396",name,True)
            else:
                draw(axes[row,0],t.additive,bins,"#126586",name+"   /   Additive",False)
                draw(axes[row,1],t.multiplicative,bins,"#a34c10",name+"   /   Multiplicative",False)
        fig.supylabel("Number of participants",x=.02,y=.47)
        fig.supxlabel("Difference in η   (multiplicative − additive)" if diff else "Estimated η",y=.032)
        pdf.savefig(fig)
        stem="participant_eta_difference_histograms" if diff else "participant_eta_histograms"
        stem += suffix
        fig.savefig(OUT/(stem+".png"),dpi=180)
        fig.savefig(OUT/(stem+".preview.png"),dpi=65)
        plt.close(fig)

