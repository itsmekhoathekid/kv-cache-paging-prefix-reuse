"""Plot paired vLLM TTFT after verifying the request-level measurements."""
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from verify import verify


def draw(folder, target):
    verify(folder)
    with (folder / 'summary.csv').open() as f:
        data = [r for r in csv.DictReader(f) if r['phase'] == 'repeat']
    reps = sorted({int(r['rep']) for r in data})
    colors = ['#214572', '#008473']
    plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 11})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 1.9 + 1.68 * len(reps)))
    fig.subplots_adjust(left=.12, right=.96, bottom=.17, top=.79, wspace=.16)
    for ax, c in zip(axes, ['1', '4']):
        rows = [r for r in data if r['concurrency'] == c]
        top = max(float(r['ttft_p95_ms']) for r in rows)
        labels = []
        for kind, name in [('shared','Chung'), ('control','Đổi mã')]:
            for rep in reps:
                y = -len(labels)
                labels.append(f'{name} · {rep+1}')
                for j, shift in enumerate([.145,-.145]):
                    r, = [r for r in rows if int(r['rep'])==rep and r['workload']==kind and int(r['apc'])==j]
                    a,b = [float(r[k]) for k in ['ttft_p50_ms','ttft_p95_ms']]
                    z = y+shift
                    ax.plot([a,b],[z,z],color=colors[j],lw=2)
                    ax.plot(a,z,'o',color=colors[j],ms=7)
                    ax.plot(b,z,'|',color=colors[j],ms=10,mew=1.6)
                    ax.text(b+.035*top,z,f'{a:.0f}',fontsize=10,color=colors[j],va='center',weight='bold')
        ax.set_xlim(0,top*1.24)
        ax.set_ylim(-len(labels)+.42,.58)
        ax.set_title(f'{c} yêu cầu đồng thời',loc='left',weight='bold',fontsize=12,pad=10)
        ax.set_yticks([-i for i in range(len(labels))],labels if c=='1' else ['']*len(labels))
        ax.axhline(-len(reps)+.5,color='#bccdd4',lw=.95)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelcolor='#344657')
        ax.grid(axis='x',color='#e1e7ea')
        ax.set_axisbelow(True)
        ax.set_xlabel('TTFT (ms)',labelpad=5)
    fig.legend(handles=[Line2D([],[],color=colors[i],lw=3,label=l) for i,l in enumerate(['Tắt APC','Bật APC'])]+
               [Line2D([],[],color='#33485a',ls='none',marker=m,ms=8,label=l) for m,l in [('o','p50 (ghi số)'),('|','p95')]],
               loc='upper center',ncol=4,frameon=False)
    fig.savefig(target,dpi=170,bbox_inches='tight',pad_inches=.12)


if __name__ == '__main__':
    draw(Path(sys.argv[1]), sys.argv[2])
