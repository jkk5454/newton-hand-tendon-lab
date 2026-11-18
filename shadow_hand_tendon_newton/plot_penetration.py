"""Plot the independently measured penetration before and after the fix."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.runtime/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out=ROOT/'outputs/penetration_fix'
    old=json.loads((out/'previous_penetration.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    time=[r['t'] for r in old['history']];depth=[r['max_mm'] for r in old['history']]
    axes[0].plot(time,depth,color='#b44d31',label='Previous: five hydro tips only (FK audit)')
    cases=(('vbd_bowden_on_hydro_ovrtx','VBD + Bowden','#225da7'),
           ('xpbd_bowden_on_hydro','XPBD + Bowden','#23846b'),('vbd_hydro','VBD + native tendons','#8f62a7'))
    for tag,label,color in cases:
        d=json.loads((out/f'{tag}.json').read_text());t=[r['t'] for r in d['history']]
        p=[r['penetration']['max_mm'] for r in d['history']]
        axes[0].plot(t,p,color=color,label=label,lw=1.2)
        axes[1].plot(t,p,color=color,label=label,lw=1.2)
    axes[1].axhline(.25,color='gray',ls='--',label='Designed compliant allowance: 0.25 mm')
    for ax in axes:
        ax.set(xlabel='Simulation time (s)',ylabel='Maximum sampled surface penetration (mm)',xlim=(0,7))
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[0].set_title('Before / after: original visible hand surfaces')
    axes[1].set_title('Fixed model: actual simulated body poses')
    fig.suptitle('Shadow Hand: full hand collision + rigid support behind hydro tips')
    fig.savefig(out/'penetration_comparison.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':main()
