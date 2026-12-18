"""Compare fixed-eta limits and finite-wealth probabilities for one additive pair."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))
from fft_project.prepare_experimental_data import prepare_experimental_data
from fft_project.eta_estimation import GAMBLE_COLUMNS, _safe_wealth
from fft_project.simulation_gamble_data import all_valid_gambles

data = prepare_experimental_data(root / "data/all_active_phase_data.csv")[0][0]
design = all_valid_gambles(np.unique(data[GAMBLE_COLUMNS]), exclude_nobrainer=True)
offers = design[GAMBLE_COLUMNS].to_numpy(float)
i = np.flatnonzero((offers == [-49, 440, 108.5, 210]).all(axis=1))[0]
assert len(offers) == 126
eta = np.linspace(-10, 10, 2001)
q = (1 - eta)[:,None]
a,b,c,d = offers.T
ev = (a+b-c-d)/2
limits = [expit(ev[i]/95), expit(1.5*ev[i]/ev.std())]
print(ev[i], ev.std(), limits)
colors = ['#066c70','#7046a5','#cc511b']
fig,axes = plt.subplots(2,2,figsize=(12,9))
fig.subplots_adjust(top=.81,bottom=.155,left=.085,right=.97,hspace=.37,wspace=.19)
fig.text(.055,.94,'How risk aversion changes the probability of choosing left',fontsize=19,weight='bold',color='#162d43')
fig.text(.055,.895,'Left: -49 or +440 points     |     Right: +108.5 or +210 points     |     Each outcome has a 50% chance',fontsize=12)
labels = ['Points-based  (β = 1/95)','SD-scaled  (β = 1.5)','Unscaled  (β = 1.5)']
for ax,w in zip(axes.flat,[100,1000,10000,None]):
    ax.set(xlim=(-10,10),ylim=(-.035,1.045),xticks=range(-10,11,2),yticks=np.arange(0,1.01,.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.19)
    ax.axhline(.5,color='#98a6af',lw=1,ls=':')
    ax.set_title(f'Wealth = {w:,} points' if w else 'Limit as wealth approaches infinity',loc='left',fontsize=13,weight='bold',color='#162d43',pad=9)
    if w:
        working = _safe_wealth(design, np.full(len(design), w), "additive")
        def change(x):
            t=np.log1p(x/working)
            return np.divide(np.expm1(q*t),q,out=np.broadcast_to(t,(len(q),len(t))).copy(),where=q!=0)
        r=(change(a)+change(b)-change(c)-change(d))/2
        # Restore each pair's utility scale before taking the SD across mixed wealths.
        gaps = working**q * r
        curves=[expit(working[i]*r[:,i]/95),expit(1.5*gaps[:,i]/gaps.std(axis=1)),expit(1.5*gaps[:,i])]
        print(w, "resets", np.count_nonzero(working != w), [v[1100] for v in curves])
        for v,col,ls,l in zip(curves,colors,['-','--','-.'],labels):
            ax.plot(eta,v,color=col,ls=ls,lw=2.5,label=l)
    else:
        for v,col,ls in zip(limits,colors,['-','--']):
            ax.axhline(v,color=col,ls=ls,lw=2.5)
            x, offset, align = (-9.6, -.08, 'left') if col == colors[0] else (9.6, .035, 'right')
            ax.text(x, v + offset, f'{v:.2%}', ha=align, color=col, weight='bold')
        for xs,y in [([-10,0],1),([0,10],.5)]:
            ax.plot(xs,[y,y],color=colors[2],lw=2.5,ls='-.')
        ax.scatter([0,0],[1,.5],s=45,edgecolors=colors[2],facecolors=[colors[2],'white'],zorder=5)
        ax.text(-9.6,.91,'100% for η < 0',color=colors[2],weight='bold')
        ax.text(9.6,.38,'50% for η > 0',ha='right',color=colors[2],weight='bold')
        ax.text(-9.6,.12,'At η = 0, the unscaled probability rounds to 100%.',fontsize=10)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.882),ncol=3,frameon=False,fontsize=11)
fig.supylabel('Probability of choosing left',x=.014,y=.48,fontsize=12)
fig.supxlabel('Risk aversion η',y=.09,fontsize=12)
fig.text(.055,.038,'SD across 126 gamble pairs at each wealth and η. Wealth resets to 1,000 for any pair that could leave zero or negative wealth.',fontsize=10)
for ext,dpi in [('png',180),('pdf',180),('preview.png',70)]:
    fig.savefig(root/'figures'/('eta_sensitivity_by_wealth.'+ext),dpi=dpi)
