"""Industry contributions to the Canada–U.S. slowdown gap and sensitivity to the break year."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from industry_accounts import industry_terms, industry_to_naics, prepare_scope
from us_comparison import ROOT, TABLES, load_matched_panels, rates, write_table

START, END = 1980, 2019
TERMS = ['within', 'between', 'capital_adjustment', 'labor_adjustment', 'total']
NAMES = {code: name.split(' [')[0].replace(' manufacturing', ' mfg.')
         for name, code in industry_to_naics.items()}
NAMES.update({
    '113-115': 'Forestry, fishing and related support',
    '311-312': 'Food, beverage and tobacco mfg.',
    '315-316': 'Apparel and leather products mfg.',
    '335': 'Electrical equipment and appliances mfg.',
    '52-53': 'Finance, insurance, real estate and leasing',
    '56': 'Administrative, support and waste services',
    '213': 'Support for mining and extraction',
})


def sector_average(scope, start, end):
    """Industry contributions in annual percentage points, with period-start within weights."""
    terms = industry_terms(scope, start, end)
    assert terms.groupby('naics').size().eq(end - start).all()
    result = 100 * terms.groupby('naics')[TERMS].mean()
    np.testing.assert_allclose(result.sum(), rates(scope, start, end), atol=1e-12)
    return result


def compare_breaks(scopes):
    rows, gaps = {}, {}
    for split in (2000, 2004):
        slowdowns = {c: sector_average(scope, START, split) - sector_average(scope, split, END)
                     for c, scope in scopes.items()}
        gaps[split] = slowdowns['Canada'] - slowdowns['U.S.']
        for country in scopes:
            rows[split, country] = slowdowns[country].total
        rows[split, 'Gap'] = gaps[split].total
    table = pd.DataFrame(rows)
    table['Change', 'Narrowing'] = gaps[2000].total - gaps[2004].total

    # Industry totals are invariant to the reference shares used to separate within and between.
    # Reassigning the same four growth observations must reproduce each row's narrowing.
    leads = []
    for start, end in [(START, 2000), (2000, 2004), (2004, END)]:
        leads.append(sector_average(scopes['U.S.'], start, end).total
                     - sector_average(scopes['Canada'], start, end).total)
    early, middle, late = leads
    np.testing.assert_allclose(table['Change', 'Narrowing'],
                               4 / 24 * (middle - early) + 4 / 19 * (middle - late), atol=1e-12)
    print('Canadian minus U.S. slowdown by accounting term (pp/year)')
    print(pd.DataFrame({split: gap.sum() for split, gap in gaps.items()}).round(4))
    return table.sort_values((2000, 'Gap'), ascending=False)


def write_industries(table):
    lines = [r'\begin{table}[p]\centering\begin{threeparttable}',
             r'\caption{Industry contributions to the Canadian and U.S. slowdowns}'
             r'\label{tab:matched_industry_gap}',
             r'\footnotesize\renewcommand{\arraystretch}{1.03}\setlength{\tabcolsep}{2.6pt}',
             r'\begin{tabular}{@{}lrrrrrrr@{}}\toprule',
             r' & \multicolumn{3}{c}{2000 break} & \multicolumn{3}{c}{2004 break} & \\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
             r'Industry & Canada & U.S. & Gap & Canada & U.S. & Gap & Narrowing \\ \midrule']
    for code, values in list(table.iterrows()) + [('Total', table.sum())]:
        if code == 'Total':
            lines.append(r'\midrule')
        numbers = [f'{v:.3f}' if abs(v) >= 0.0005 else '0.000' for v in values]
        lines.append(' & '.join([NAMES[code] if code != 'Total' else code, *numbers]) + r' \\')
    lines += [r'\bottomrule\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
              r'\item Annual log percentage points. Country columns give the fall in the industry'
              r" contribution to its own country's aggregate TFP growth from before to after the break."
              r' Gap is Canada less the United States. Narrowing is the 2000 gap less the 2004 gap.'
              r' Values are rounded after aggregation.',
              r'\end{tablenotes}\end{threeparttable}\end{table}']
    (TABLES / 'matched_industry_gap.tex').write_text('\n'.join(lines) + '\n')


def gap_at_break(growth, split):
    slowdown = growth.loc[:split].mean() - growth.loc[split + 1:].mean()
    return slowdown['Canada'] - slowdown['U.S.']


def compare_growth_lead(scopes, start, end):
    """Separate industry TFP and GDP-share differences in the U.S. minus Canadian growth rate."""
    keys = ['year', 'naics']
    ca, us = [industry_terms(scopes[country], start, end).set_index(keys).sort_index()
              for country in ('Canada', 'U.S.')]
    pd.testing.assert_index_equal(ca.index, us.index, exact=False)
    assert ca.index.is_unique and ca.groupby(level='naics').size().eq(end - start).all()
    growth_gap = us.tfp_growth - ca.tfp_growth
    share_gap = us.b - ca.b
    # b already averages the two adjacent GDP shares for each year's growth observation.
    # Averaging the two bilateral reference choices splits their interaction equally.
    references = {
        'Bilateral average': ((us.b + ca.b) / 2, (us.tfp_growth + ca.tfp_growth) / 2),
        'Canadian GDP shares': (ca.b, us.tfp_growth),
        'U.S. GDP shares': (us.b, ca.tfp_growth),
    }
    rows = []
    lead = rates(scopes['U.S.'], start, end).total - rates(scopes['Canada'], start, end).total
    for name, (common_shares, common_growth) in references.items():
        terms = pd.DataFrame({
            'Industry TFP': common_shares * growth_gap,
            'GDP shares': share_gap * common_growth,
            'Capital weights': us.capital_adjustment - ca.capital_adjustment,
            'Labor weights': us.labor_adjustment - ca.labor_adjustment,
        })
        np.testing.assert_allclose(terms.sum(axis=1), us.total - ca.total, atol=1e-12)
        annual = 100 * terms.groupby(level='year').sum()
        np.testing.assert_allclose(annual.mean().sum(), lead, atol=1e-12)
        rows.append((name, [*annual.mean(), lead]))
        if name == 'Bilateral average':
            print('U.S. growth lead by matched industry, annual percentage points')
            industries = 100 * terms.groupby(level='naics').mean()
            print(industries.rename(index=NAMES).sort_values('Industry TFP', ascending=False).round(4))
    write_table(TABLES / 'matched_growth_lead.tex',
                f'Accounting for the U.S. lead in TFP growth, {start + 1}--{end}',
                'tab:matched_growth_lead', [*terms.columns, 'U.S. lead'], rows,
                'Annual percentage points, United States less Canada. Each row applies the indicated'
                ' GDP shares to both countries\' industry TFP growth. The GDP-share term values the'
                ' difference in shares at average industry growth in the first row, U.S. growth in'
                ' the second and Canadian growth in the third. All calculations use annual weights'
                ' and the same 35 industries. Capital and labor retain the national factor-cost adjustments.')


def break_diagnostics(growth):
    """Search a single mean shift; bootstrap the search under a constant mean."""
    data = growth.assign(gap=growth['Canada'] - growth['U.S.'])
    values = data.to_numpy()
    n = len(values)
    counts = np.arange(8, n - 8 + 1)
    def explained_fraction(x):
        cumulative = x.cumsum(axis=-2)
        pre_sum = cumulative[..., counts - 1, :]
        diff = pre_sum / counts[:, None] - (cumulative[..., -1:, :] - pre_sum) / (n - counts[:, None])
        between = (counts * (n - counts) / n)[:, None] * diff**2
        return between / ((x - x.mean(axis=-2, keepdims=True))**2).sum(axis=-2, keepdims=True)

    fraction = explained_fraction(values)
    result = pd.DataFrame({'last pre year': growth.index[counts[fraction.argmax(axis=0)] - 1],
                           'fraction explained': fraction.max(axis=0)}, index=data.columns)
    centered = values - values.mean(axis=0)
    for block in (3, 5):
        rng = np.random.default_rng(3971)
        # Draw whole years jointly across countries and wrap blocks at the sample endpoints.
        starts = rng.integers(n, size=(9999, (n + block - 1) // block, 1))
        indices = ((starts + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
        bootstrap = explained_fraction(centered[indices]).max(axis=1)
        result[f'p (block {block})'] = (1 + (bootstrap >= fraction.max(axis=0)).sum(axis=0)) / (len(starts) + 1)
    return result


def plot_sensitivity(growth):
    figpath = ROOT / 'figures/matched_break_sensitivity.pdf'
    samples = {'All years': growth, 'Excluding 2008 and 2009 growth': growth.drop([2008, 2009])}
    splits = range(1988, 2012)  # At least eight annual observations per side in the full panel.
    with plt.rc_context({'font.family': 'serif', 'font.serif': ['Palatino'], 'text.usetex': True}):
        fig, ax = plt.subplots(figsize=(7.0, 3.35), layout='constrained')
        ax.axhline(0, color='0.5', linewidth=0.75)
        for year in (2000, 2004):
            ax.axvline(year, color='0.75', linestyle=':', linewidth=0.9)
        for (label, sample), color, style in zip(samples.items(), ['#002855', '#007c61'], ['-', '--']):
            gaps = pd.Series({year: gap_at_break(sample, year) for year in splits})
            ax.plot(gaps, color=color, linestyle=style, linewidth=1.9, label=label)
            ax.scatter([2000, 2004], gaps.loc[[2000, 2004]], s=22, color=color, zorder=3)
            print(label, gaps.loc[[2000, 2002, 2004, 2005, 2006, 2007]].round(4).to_dict())
        ax.set(xlim=(1988, 2011), xticks=[1988, 1992, 1996, 2000, 2004, 2008, 2011],
               xlabel='Last year of the pre-break period', ylabel='Slowdown gap (pp per year)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.15)
        ax.legend(frameon=False, fontsize=9, loc='lower left')
        fig.savefig(figpath, transparent=True, metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)


def main():
    plt.switch_backend('Agg')
    ca, us = load_matched_panels()
    scopes = {name: prepare_scope(panel, '', set()) for name, panel in [('Canada', ca), ('U.S.', us)]}
    industries = compare_breaks(scopes)
    write_industries(industries)
    compare_growth_lead(scopes, 2000, 2004)
    growth = pd.DataFrame({name: 100 * industry_terms(scope, START, END).groupby('year').total.sum()
                           for name, scope in scopes.items()})
    for split in (2000, 2004):
        np.testing.assert_allclose(industries[split, 'Gap'].sum(), gap_at_break(growth, split), atol=1e-12)
    rows = []
    for start, end in [(1980, 1995), (1995, 2000), (2000, 2004), (2004, 2019)]:
        ca_rate, us_rate = growth.loc[start + 1:end, ['Canada', 'U.S.']].mean()
        rows.append((f'{start + 1}--{end}', [ca_rate, us_rate, us_rate - ca_rate]))
    write_table(TABLES / 'matched_growth_windows.tex', 'When did U.S. productivity growth pull ahead?',
                'tab:matched_growth_windows', ['Canada', 'United States', 'U.S. lead'], rows,
                'Average annual log TFP growth in the 35 matched industries. Row labels give the years'
                ' in which growth is observed. The U.S. lead is measured in percentage points per year.')
    plot_sensitivity(growth)
    print(break_diagnostics(growth).round(4).to_string())


if __name__ == '__main__':
    main()
