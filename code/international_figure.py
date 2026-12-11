"""Plot the full-coverage international comparison from international_comparison.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[1]


def plot_comparison(results, figures, *, name='international_productivity_comparison', countries=12):
    data = pd.read_csv(results / 'comparison.csv')
    data = data[(data.scope == 'pooled11') & (data.start == 1995) & (data.end == 2019)
                & (data.method == 'factor_cost') & (data.country != 'United States (EU KLEMS)')]
    slowdown = data.pivot(index='country', columns='split', values='total_drop').sort_values(2000, ascending=False)
    growth = data[data.split == 2004].set_index('country').total_post.reindex(slowdown.index)
    if slowdown.shape != (countries, 2) or slowdown.isna().any().any() or growth.isna().any():
        raise ValueError(f'Expected a balanced {countries}-country sample at both breaks')

    navy, green, grey = '#002855', '#007c61', '#52616b'
    y = np.arange(len(slowdown))
    with plt.rc_context({'font.family': 'serif', 'font.serif': ['Palatino', 'DejaVu Serif'],
                         'font.size': 10, 'pdf.fonttype': 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 5.6 + .27 * (countries - 12)), sharey=True,
                                          gridspec_kw={'width_ratios': [1.6, 1]})
        fig.subplots_adjust(left=.155, right=.975, top=.84, bottom=.18, wspace=.12)
        for ax, title, subtitle in [(left, 'Size of the slowdown', 'Pre-break minus post-break growth (pp per year)'),
                                    (right, 'Growth after 2004', 'Annual TFP growth, 2005–2019 (%)')]:
            ax.set_title(title, loc='left', y=1.10, pad=0, size=15, color=navy, weight='bold')
            ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=grey, fontsize=9)
            ax.axvline(0, lw=1, color='#758592', zorder=1)
            ax.grid(axis='x', color='#dce1e4', lw=.6)
            ax.set_axisbelow(True)
            ax.axhspan(slowdown.index.get_loc('Canada') - .42, slowdown.index.get_loc('Canada') + .42,
                       color='#edf2f6', zorder=0)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
        left.hlines(y, slowdown.min(axis=1), slowdown.max(axis=1), color='#99a6b1', linewidth=1.5)
        left.scatter(slowdown[2000], y, label='2000 break', color=navy, s=34, zorder=3)
        left.scatter(slowdown[2004], y, label='2004 break', color='white', edgecolors=green,
                     marker='D', linewidths=1.5, s=32, zorder=4)
        left.set_xlim(-2.15, 2.95)
        left.xaxis.set_major_locator(FixedLocator([-2,-1,0,1,2]))
        left.set_yticks(y, slowdown.index)
        left.set_ylim(len(y) - .45, -.55)
        for tick in left.get_yticklabels():
            if tick.get_text() == 'Canada':
                tick.set_weight('bold')
                tick.set_color(navy)
        right.barh(y, growth, height=.42, color=[navy if c == 'Canada' else '#94a9b6' for c in growth.index])
        for i, value in enumerate(growth):
            right.text(value + (.025 if value >= 0 else -.025), i, f'{value:.2f}'.replace('-', '−'),
                       ha='left' if value >= 0 else 'right', va='center', fontsize=9)
        right.set_xlim(-.67,1.43)
        right.xaxis.set_major_locator(FixedLocator([-.5,0,.5,1]))
        left.legend(loc='upper left', bbox_to_anchor=(0,-.075), borderaxespad=0, ncol=2,
                    frameon=False, handletextpad=.35, columnspacing=1.5)
        fig.text(.025,.025, 'Matched market industries, 11 groups. Sources: national production accounts, EU KLEMS & INTANProd.',
                 fontsize=8, color=grey)
        for suffix in ['pdf', 'png']:
            fig.savefig(figures / f'{name}.{suffix}', dpi=160, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    plot_comparison(ROOT / 'data/euklems_intanprod/results', ROOT / 'figures')
