"""Matched Canadian and U.S. industry productivity accounting, 1961–2019."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bilateral_industries import CANADA_GROUPS, CROSSWALK, US_GROUPS
from industry_accounts import annual_decomposition, load_canadian_panel, prepare_scope
from us_network import us_network

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
PERIODS = [(1961, 2019), (1961, 1980), (1980, 2000), (2000, 2019)]
BEFORE, AFTER = PERIODS[2:]
SCOPES = {'': set(), '_no_oge': {'211'}, '_no_stagnant': {'211', '212', '52-53'}}
US_FIELDS = {
    'VA': 'va', 'GO': 'gross_output', 'CAP': 'capital_cost', 'LAB': 'labor_cost',
    'II': 'intermediate_cost', 'VA_QI': 'real_va', 'GO_QI': 'real_gross_output',
    'CAP_QI': 'capital', 'LAB_QI': 'labor', 'II_QI': 'intermediates',
    'TFPVA': 'tfp', 'TFPGO': 'gross_output_tfp',
}
VOLUMES = {'real_va': 'va', 'real_gross_output': 'gross_output', 'capital': 'capital_cost',
           'labor': 'labor_cost', 'intermediates': 'intermediate_cost'}


def verify_source_productivity(data, key):
    """Check both residual definitions against independent source TFP indices before grouping."""
    by_industry = data[key]
    growth = np.log(data[[*VOLUMES, 'tfp', 'gross_output_tfp']]).groupby(by_industry).diff()
    for output, index, inputs in [('real_va', 'tfp', ['capital', 'labor']),
                                  ('real_gross_output', 'gross_output_tfp', ['capital', 'labor', 'intermediates'])]:
        costs = data[[VOLUMES[q] for q in inputs]]
        shares = costs.div(costs.sum(axis=1), axis=0)
        midpoint = (shares + shares.groupby(by_industry).shift()) / 2
        midpoint.columns = inputs
        error = growth[output] - (midpoint * growth[inputs]).sum(axis=1, skipna=False) - growth[index]
        for start, end in PERIODS:
            active = data.year.between(start + 1, end)
            errors = error[active].groupby(by_industry[active]).mean()
            if not np.isfinite(errors).all() or 100 * errors.abs().max() > 0.001:
                raise ValueError(f'{index} disagrees with source productivity in {start}--{end}')


def group_midpoint(share):
    return (share + share.groupby(level='group').shift()) / 2


def aggregate_quantities(data, source_key, volumes):
    """Chain source quantities using their own midpoint expenditure shares and compute VA TFP."""
    keys = ['group', 'year']
    totals = data.groupby(keys)[list(volumes.values())].sum().sort_index()
    for quantity, cost in volumes.items():
        share = data[cost] / data.groupby(keys)[cost].transform('sum')
        midpoint = (share + share.groupby(data[source_key]).shift()) / 2
        growth = np.log(data[quantity]).groupby(data[source_key]).diff()
        totals[f'{quantity}_growth'] = (midpoint * growth).groupby([data[k] for k in keys]).sum(min_count=1)
    primary = totals.capital_cost + totals.labor_cost
    capital_share = group_midpoint(totals.capital_cost / primary)
    totals['tfp_growth'] = (totals.real_va_growth - capital_share * totals.capital_growth
                            - (1 - capital_share) * totals.labor_growth)
    return totals


def matched_panel(raw, source_key, mapping):
    """Construct group quantity growth using within-group, input-specific midpoint shares."""
    data = raw.loc[raw[source_key].astype(str).isin(mapping) & raw.year.between(1961, 2019)].copy()
    data = data.sort_values([source_key, 'year'])
    data['group'] = data[source_key].astype(str).map(mapping)
    assert set(data[source_key].astype(str)) == set(mapping)
    assert not data.duplicated([source_key, 'year']).any()
    assert data.groupby('year').size().reindex(range(1961, 2020)).eq(len(mapping)).all()
    fields = [*VOLUMES, *VOLUMES.values(), 'tfp', 'gross_output_tfp']
    if not (np.isfinite(data[fields]).all().all() and (data[fields] > 0).all().all()):
        raise ValueError('Missing or nonpositive source quantity or current-dollar value')
    verify_source_productivity(data, source_key)
    totals = aggregate_quantities(data, source_key, VOLUMES)
    all_cost = totals.capital_cost + totals.labor_cost + totals.intermediate_cost
    totals['go_tfp_growth'] = totals.real_gross_output_growth
    for factor in ['capital', 'labor', 'intermediates']:
        totals['go_tfp_growth'] -= group_midpoint(totals[VOLUMES[factor]] / all_cost) * totals[f'{factor}_growth']
    return totals.reset_index().rename(columns={'group': 'naics'})


def load_matched_panels():
    ca = matched_panel(load_canadian_panel(DATA), 'naics', CANADA_GROUPS)
    us_raw = pd.read_excel(DATA / 'us_production_accounts.xlsx', sheet_name='Data_44Ind_1947to2023')
    us = matched_panel(us_raw.rename(columns=US_FIELDS), 'industry_id', US_GROUPS)
    assert set(ca.naics) == set(us.naics) == {row[0] for row in CROSSWALK}
    return ca, us


def rates(scope, start, end):
    annual = annual_decomposition(scope, start, end).set_index('year').loc[start + 1:end]
    assert len(annual) == end - start and annual.notna().all().all()
    np.testing.assert_allclose(annual.iloc[:, :4].sum(axis=1), annual.total, atol=1e-12)
    return 100 * annual.mean()


def domar_rates(panel, start, end):
    weights = panel.gross_output / panel.groupby('year').va.transform('sum')
    midpoint = (weights + weights.groupby(panel.naics).shift()) / 2
    base = weights[panel.year == start].set_axis(panel.loc[panel.year == start, 'naics'])
    observed = panel.year.between(start + 1, end)
    growth = panel.loc[observed, 'go_tfp_growth']
    within = panel.loc[observed, 'naics'].map(base) * growth
    current = midpoint[observed] * growth
    return 100 * pd.Series({'within': within.sum(), 'changing weights': (current-within).sum(),
                            'total': current.sum()}) / (end - start)


def metrics(panel, network):
    baseline = prepare_scope(panel, '', set())
    results = pd.DataFrame({period: rates(baseline, *period) for period in PERIODS})
    results['slowdown'] = results[BEFORE] - results[AFTER]
    checks = {}
    go = pd.DataFrame({p: domar_rates(panel, *p) for p in [BEFORE, AFTER]})
    np.testing.assert_allclose(go.loc['within'] + go.loc['changing weights'], go.loc['total'])
    for row in go.index:
        checks['Gross output, ' + row] = go.loc[row].to_numpy()
    for suffix, excluded in SCOPES.items():
        merged = panel.loc[panel.year >= 1980].merge(network, on='year', how='left', validate='many_to_one')
        alternative = prepare_scope(merged, suffix, excluded, network=True)
        vals = [rates(alternative, *p) for p in [BEFORE, AFTER]]
        checks['Network'+suffix] = [v.total for v in vals]
        subset = prepare_scope(panel, suffix, excluded)
        actual = [rates(subset, *p) for p in [BEFORE, AFTER]]
        for original, changed in zip(actual, vals):
            np.testing.assert_allclose(original[['productivity','baumol']], changed[['productivity','baumol']])
        if suffix:
            checks['Value added'+suffix] = [v.total for v in actual]
            checks['Within'+suffix] = [v.productivity for v in actual]
    for year in (1980, 2000):
        weight = baseline.loc[baseline.year == year].set_index('naics').base_share
        checks[f'Fixed {year} GDP shares'] = [
            100 * weight.dot(baseline[baseline.year.between(s + 1, e)].groupby('naics').tfp_growth.mean())
            for s, e in [BEFORE, AFTER]]
    for row in ('productivity', 'total'):
        checks['2004 split, ' + row] = [rates(baseline, *p)[row] for p in [(1980, 2004), (2004, 2019)]]
    check = pd.DataFrame.from_dict(checks, orient='index', columns=['Pre','Post'])
    check['slowdown'] = check.Pre - check.Post
    return results, check


def write_table(path, title, tag, header, rows, note):
    lines = [r'\begin{table}[htbp]\centering\begin{threeparttable}',
             rf'\caption{{{title}}}\label{{{tag}}}', r'\small\renewcommand{\arraystretch}{1.25}\setlength{\tabcolsep}{3.5pt}',
             r'\begin{tabular}{l' + 'r' * len(header) + r'}\hline\hline',
             ' & ' + ' & '.join(header) + r' \\ \hline']
    for label, values in rows:
        if values is None:
            lines.append(rf'\multicolumn{{{len(header)+1}}}{{l}}{{\textit{{{label}}}}} \\')
        else:
            formatted = [f'{v:.3f}' if abs(v) >= 0.0005 else '0.000' for v in values]
            lines.append(' & '.join([label, *formatted]) + r' \\')
    lines += [r'\hline\hline\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
              r'\item ' + note, r'\end{tablenotes}\end{threeparttable}\end{table}']
    path.write_text('\n'.join(lines) + '\n')


def plot_growth(panels):
    """Trailing five-year mean of annual TFP growth; omit the opening endpoint."""
    with plt.rc_context({'font.family': 'serif', 'font.serif': ['Palatino'], 'text.usetex': True}):
        fig, ax = plt.subplots(figsize=(7.0, 3.45), layout='constrained')
        styles = {'United States': ('#002855', '-'), 'Canada': ('#007c61', '--')}
        for country, panel in panels.items():
            scope = prepare_scope(panel, '', set())
            growth = annual_decomposition(scope, 1961, 2019).set_index('year').total.iloc[1:] * 100
            trend = growth.rolling(5).mean().dropna()
            color, line = styles[country]
            ax.plot(trend.index, trend, label=country, color=color, linestyle=line, linewidth=2)
        ax.axhline(0, color='0.45', linewidth=0.6)
        ax.axvline(2000, color='0.5', linewidth=0.8, linestyle=':')
        ax.set(xlim=(1966, 2019), xticks=[1970, 1980, 1990, 2000, 2010, 2019],
               ylabel=r'Annual TFP growth (\%)')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.legend(frameon=False, ncol=2)
        fig.savefig(ROOT/'figures/tfp_growth_us_canada.pdf', transparent=True,
                    metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canada-network', type=Path, help='Precomputed output of io_can.py --matched')
    args = parser.parse_args()
    ca, us = load_matched_panels()
    with TemporaryDirectory() as tmp:
        path = args.canada_network
        if path is None:
            path = Path(tmp) / 'matched.csv'
            subprocess.run([sys.executable, str(ROOT/'code/io_can.py'), '--matched', '--output', str(path)], check=True)
        raw_weights = pd.read_csv(path, dtype={'naics': str})
        assert set(raw_weights.naics) == set(ca.naics)
        ca_weights = raw_weights.drop(columns=['naics','lambda']).drop_duplicates()
    countries = {'United States': metrics(us, us_network(DATA, us, SCOPES)), 'Canada': metrics(ca, ca_weights)}
    plot_growth({'United States': us, 'Canada': ca})
    rows = []
    labels = {'productivity':'Within industries', 'baumol':'Changing GDP shares',
              'capital':'Capital weighting adjustment', 'labor':'Labor weighting adjustment', 'total':'Total'}
    for country, (baseline, checks) in countries.items():
        print(country, baseline.to_string(), checks.to_string(), sep='\n')
        rows.append((country, None))
        rows.extend((label, baseline.loc[key]) for key, label in labels.items())
    write_table(TABLES/'tfp_decomposition_us_matched.tex', 'Productivity growth in matched U.S. and Canadian industries',
                'tab:tfp_decomposition_usa', [f'{s}--{e}' for s,e in PERIODS]+['Slowdown'], rows,
                'Annual log percentage points. Both countries use the same 35 industry groups, national factor-cost shares and period-start GDP weights. Slowdown subtracts 2000--2019 growth from 1980--2000 growth before rounding.')
    rows = []
    for key,label in [('Network','Domestic-network total'), ('Gross output, total','Gross-output Domar total'),
                      ('Gross output, within','Within industries, gross output'),
                      ('Gross output, changing weights','Changing Domar weights'),
                      ('Fixed 1980 GDP shares','Within, common 1980 shares'),
                      ('Fixed 2000 GDP shares','Within, common 2000 shares'),
                      ('Value added_no_oge','Excluding oil and gas'),('Within_no_oge','Within, excluding oil and gas'),
                      ('Network_no_oge','Network, excluding oil and gas'),
                      ('Value added_no_stagnant','Excluding oil/gas, mining, F.I.R.E.'),
                      ('Within_no_stagnant','Within, same exclusions'),
                      ('Network_no_stagnant','Network, same exclusions'),
                      ('2004 split, total','2004 break, total'),('2004 split, productivity','2004 break, within')]:
        rows.append((label,np.concatenate([value[1].loc[key].values for value in countries.values()])))
    write_table(TABLES/'tfp_decomposition_us_checks.tex', 'Robustness of the matched comparison',
                'tab:us_checks',['U.S. pre','Post','Drop','Canada pre','Post','Drop'],rows,
                'Annual log percentage points. Pre and post denote 1980--2000 and 2000--2019, except in the final two rows (1980--2004 and 2004--2019). Drop is pre less post. Negative values in that column indicate faster growth. Exclusion totals use aggregate factor costs unless labeled network. Fixed-share rows use one national set of industry weights on both sides of 2000.')


if __name__ == '__main__':
    main()
