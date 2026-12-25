"""Render verified answer-quality and generation-work results for the manuscript."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'feedback_quality_cost-data.json').read_text())
METHODS = ['IRCoT','ChainRAG','YuxiRAG']
LABELS = ['IRCoT', 'ChainRAG', 'YuxiRAG']
DATASETS = ['musique', '2wiki']
# Stable method identities; light segments use the same hue blended toward white.
# Match the current intro figure: blue #275D7A and orange #A96537.
# Stage tinting remains darker/lighter.
PALETTE = ['#777777', '#A96537', '#275D7A']
font_manager.findfont('Times New Roman', fallback_to_default=False)
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 7,
    'legend.fontsize': 8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.65,
    'axes.edgecolor': '#666666', 'text.color': '#222222',
    'axes.labelcolor': '#222222', 'xtick.color': '#333333',
    'ytick.color': '#333333', 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'svg.fonttype': 'none',
})

fig, panels = plt.subplots(1, 4, figsize=(7.15, 2.22))
axs = panels.reshape(2, 2)
fig.subplots_adjust(left=.045, right=.995, top=.76, bottom=.245, wspace=.34)
centers = np.array([0., 1.12])
offsets = np.array([-.21, 0., .21])
width = .175

def tint(c):
    return tuple(.38 * np.array(colors.to_rgb(c)) + .62)

def decorate(ax, title, ylabel, maximum, ticks):
    ax.set_title(title, loc='left', pad=7, fontweight='bold')
    # Units are included in the compact panel heading.
    ax.set_ylim(0, maximum)
    ax.set_yticks(ticks)
    ax.set_xticks(centers, ['MuSiQue', '2Wiki'])
    ax.set_xlim(-.55, 1.67)
    ax.tick_params(axis='x', length=0, pad=7)
    ax.tick_params(axis='y', length=3)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='#E5E7EA', linewidth=.55)


for j, (method, label, color) in enumerate(zip(METHODS, LABELS, PALETTE)):
    x = centers + offsets[j]
    em = np.array([DATA[d][method]['EM'] for d in DATASETS])
    f1 = np.array([DATA[d][method]['F1'] for d in DATASETS])
    values = [DATA[d][method]['means'] for d in DATASETS]
    qc,dc,qt,dt = (np.array([o[k] for o in values])/divisor
                  for k,divisor in [('q_calls',1),('r_calls',1),('q_total',1000),('r_total',1000)])
    for ax, vals in [(axs[0, 0], em), (axs[0, 1], f1)]:
        ax.bar(x, vals, width=width, color=color, linewidth=0, zorder=3)
    for ax, base, top in [(axs[1, 0], qc, dc), (axs[1, 1], qt, dt)]:
        ax.bar(x, base, width=width, color=color, linewidth=0, zorder=3)
        ax.bar(x, top, width=width, bottom=base, color=tint(color), linewidth=0, zorder=3)
        for i, (xx, total) in enumerate(zip(x, base + top)):
            text = f'{total:.1f}'
            ax.annotate(text, (xx, total), xytext=(0, 7 if j % 2 else 2),
                        textcoords='offset points', ha='center', va='bottom', fontsize=6.5)
decorate(axs[0, 0], '(a) EM (%)', 'EM (%)', 80, [0, 20, 40, 60, 80])
decorate(axs[0, 1], '(b) F1 (%)', 'F1 (%)', 80, [0, 20, 40, 60, 80])
decorate(axs[1, 0], '(c) Calls / question', 'Calls per question', 13, [0, 3, 6, 9, 12])
decorate(axs[1, 1], '(d) Tokens / question (k)', 'Tokens per question (k)', 85, [0, 20, 40, 60, 80])

fig.legend([Patch(facecolor=c) for c in PALETTE], LABELS,
           loc='upper center', bbox_to_anchor=(.52, 1.01), ncol=3,
           frameon=False, handlelength=1.45, columnspacing=2.2)
fig.legend([Patch(facecolor='#717171'), Patch(facecolor='#C9C9C9')],
           ['Retrieval (Qwen3.5-9B)', 'Answering (DeepSeek V4.1 Flash)'],
           loc='lower center', bbox_to_anchor=(.52, .015), ncol=2,
           frameon=False, handlelength=1.45, columnspacing=2.)
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(HERE / f'feedback_quality_cost.{ext}', dpi=220,
                facecolor='white', metadata={'Creator': 'Matplotlib', 'CreationDate': None} if ext == 'pdf' else None)
