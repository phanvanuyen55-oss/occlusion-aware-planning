"""Plot speed, VRU clearance and longitudinal acceleration."""
import argparse
import csv
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',required=True,help='Label=run_directory, e.g. Proposed=results/scene1_proposed')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(8,8),layout='constrained')
    styles=[('#008c73','-'),('#e66b35','--'),('#8064aa','-')]
    for index,spec in enumerate(a.runs):
        label,path=spec.split('=',1)
        with (Path(path)/'states.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        t=[float(r['time_s']) for r in rows];color,ls=styles[index%len(styles)]
        for ax,key in zip(axes,['v','vru_gap_m','a']):
            ax.plot(t,[float(r[key]) for r in rows],label=label,color=color,linestyle=ls,linewidth=1.5)
    for ax,label in zip(axes,['Speed (m/s)','Ego-VRU clearance (m)','Acceleration (m/s²)']):
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,ncol=3);axes[-1].set_xlabel('Time (s)')
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=300);plt.close(fig)
    print(str(a.output.resolve()))


if __name__=='__main__':main()
