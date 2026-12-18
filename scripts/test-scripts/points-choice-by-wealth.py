"""Show the same experimental gamble pair in utility and point units."""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fft_project.prepare_experimental_data import prepare_experimental_data
from fft_project.eta_estimation import make_points_gap, GAMBLE_COLUMNS

data = prepare_experimental_data(ROOT / "data/all_active_phase_data.csv")[0][0]
pair = data.loc[(data[GAMBLE_COLUMNS] == [-49, 440, 108.5, 210]).all(axis=1)].iloc[:1]
assert len(pair) == 1
beta = 1 / 95
eta = int(sys.argv[1]) if len(sys.argv) > 1 else 1
if eta not in (0, 1):
    raise ValueError("Choose 0 for linear utility or 1 for log utility.")
ink = "#162d43"
plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":ink,
                     "xtick.color":ink, "ytick.color":ink, "axes.edgecolor":"#bbc9d5"})
fig = plt.figure(figsize=(13,7.6))
grid = fig.add_gridspec(3,2,left=.08,right=.97,top=.754,bottom=.14,hspace=.65,wspace=.24,width_ratios=[1,1.65])
title = "How wealth changes the probability of choosing left" if eta else "Linear utility gives the same choice probability at every wealth level"
fig.text(.045,.93,title,fontsize=19,weight="bold")
fig.text(.046,.873,"Left gamble   -49 or +440       |       Right gamble   +108.5 or +210       |       Each outcome has a 50% chance",fontsize=13)
fig.text(.08,.802,"Utility gap D",weight="bold",fontsize=14)
ax=fig.add_subplot(grid[:,1])
fig.text(ax.get_position().x0,.802,"Gap in points G = wD" if eta else "Gap in points G = D",weight="bold",fontsize=14)
def style(a):
    a.set_ylim(0,1)
    a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',color='#e4ebf0')
    a.axvline(0,color='#acbbc6',lw=1,ls='--')
    a.tick_params(length=0,pad=5)
x=np.linspace(-380,380,601)
style(ax)
ax.set(xlim=(-380,380),xticks=[-300,-200,-100,0,100,200,300],yticks=np.arange(0,1.01,.1),xlabel='Left advantage in points',ylabel='Probability of choosing left')
ax.plot(x,expit(x*beta),color=ink,lw=3)
for j,(w,c,offset) in enumerate(zip([100,1000,10000],['#b4431b','#007973','#5542aa'],[(-55,44),(64,-58),(130,25)])):
    g=make_points_gap(pair,[w],'additive')(eta)[0]
    scale=w**eta
    d=g/scale
    p=expit(beta*g)
    print(w,d,g,p)
    a=fig.add_subplot(grid[j,0])
    style(a)
    lim=380/scale
    a.set(xlim=(-lim,lim),xticks=np.array([-300,-150,0,150,300])/scale,yticks=[0,.5,1])
    a.plot(x/scale,expit(beta*x),lw=2.4,color=c)
    a.set_title(f'Wealth {w:,}     D = {d:+.5f}',loc='left',fontsize=11,color=c,weight='bold')
    for axis,t in [(a,d),(ax,g)]:
        axis.scatter(t,p,s=86,c=c,edgecolor='white',lw=1.3,zorder=5)
    if not eta:
        if j < 2:
            continue
        c, offset = ink, (-105, 68)
        ax.scatter(g,p,s=100,color=ink,edgecolor='white',zorder=6)
        label = f'All three wealth levels\n{g:+.2f} points   {p:.2%}'
    else:
        label = f'Wealth {w:,}\n{g:+.1f} points   {p:.1%}'
    ax.annotate(label,(g,p),xytext=offset,textcoords='offset points',ha='center',va='center',color=c,weight='bold',arrowprops=dict(arrowstyle='-',color=c,shrinkB=6),bbox=dict(fc='white',ec='none',pad=1.5))
utility = r'Log utility ($\eta=1$)' if eta else r'Linear utility ($\eta=0$)'
fig.text(.08,.038,utility + r'      $\beta=1/95$ per point      $P(\mathrm{left})=1/(1+e^{-G/95})$',fontsize=11)
out=ROOT/'figures'/('points_choice_by_wealth' if eta else 'points_choice_by_wealth_eta0')
out.parent.mkdir(exist_ok=True)
for ext,dpi in [('.png',200),('.pdf',200),('.preview.png',75)]:
    fig.savefig(str(out)+ext,dpi=dpi)

