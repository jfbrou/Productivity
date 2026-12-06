"""Conventional revenue-based Domar benchmark for the paper's industry sample."""

import numpy as np
import pandas as pd


def reconcile_domar(scope):
    """Reconcile the paper less the revenue-based Domar sum, in annual log points.

    If measured costs exhaust sales, intermediates have the same share of cost
    and revenue. With consistent quantity indexes the current-weight industry
    contributions then coincide to first order (Gu, Statistics Canada, 2018,
    eqs. 3–7). Keep finite-year weighting and published index differences explicit.
    """
    fields = ['intermediate_cost', 'intermediates', 'real_gross_output', 'gross_output',
              'gross_output_tfp']
    if not np.isfinite(scope[fields]).all().all() or (scope[fields] <= 0).any().any():
        raise ValueError('The Domar reconciliation needs complete positive industry series')
    industries = scope['naics']
    years = scope['year']

    def midpoint(series):
        return (series + series.groupby(industries).shift()) / 2

    def growth(field):
        return np.log(scope[field]).groupby(industries).diff()

    va_weight = scope['b']
    domar = midpoint(scope['gross_output'] / scope['va'].groupby(years).transform('sum'))
    primary_cost = scope['capital_cost'] + scope['labor_cost']
    all_cost = primary_cost + scope['intermediate_cost']
    revenue_m = midpoint(scope['intermediate_cost'] / scope['gross_output'])
    cost_m = midpoint(scope['intermediate_cost'] / all_cost)
    cost_k = midpoint(scope['capital_cost'] / all_cost)
    capital = scope['capital_growth']
    labor = scope['labor_growth']
    primary_growth = scope['alpha_k'] * capital + scope['alpha_l'] * labor
    materials = growth('intermediates')
    output = growth('real_gross_output')
    gross_tfp = growth('gross_output_tfp')
    net_tfp = scope['tfp_growth']

    terms = pd.DataFrame(index=scope.index)
    terms['Intermediate cost versus sales share'] = domar * (cost_m - revenue_m) * (materials - primary_growth)
    # Averages of products and products of annual averages need not coincide.
    terms['Midpoint weights'] = (
        (domar * revenue_m - (domar - va_weight)) * (materials - primary_growth)
        + domar * (cost_k - (1 - cost_m) * scope['alpha_k']) * (capital - labor)
    )
    terms['Published output and intermediate volume indexes'] = (
        va_weight * scope['real_va_growth'] - domar * output + (domar - va_weight) * materials
    )
    implied_gross_tfp = output - cost_m * materials - cost_k * capital - (1 - cost_m - cost_k) * labor
    terms['Published MFP index reconciliation'] = (
        va_weight * (net_tfp - scope['real_va_growth'] + primary_growth)
        - domar * (gross_tfp - implied_gross_tfp)
    )
    industry_gap = va_weight * net_tfp - domar * gross_tfp
    observed = years > years.min()
    np.testing.assert_allclose(terms.loc[observed].sum(axis=1, skipna=False), industry_gap[observed],
                               atol=1e-12, rtol=0)

    # First combine industries using aggregate primary-cost shares, then
    # compare the result with inputs weighted inside each industry's value added.
    sample_k = midpoint(scope['capital_cost'].groupby(years).transform('sum')
                        / primary_cost.groupby(years).transform('sum'))
    k_input = scope['omega_k'] * capital
    l_input = scope['omega_l'] * labor
    terms['Industry GDP versus primary-cost weights'] = (
        va_weight * primary_growth - sample_k * k_input - (1 - sample_k) * l_input
    )
    paper_gap = industry_gap + scope['capital_adjustment'] + scope['labor_adjustment']
    np.testing.assert_allclose(terms.loc[observed].sum(axis=1, skipna=False), paper_gap[observed],
                               atol=1e-12, rtol=0)
    terms['Total gap'] = paper_gap
    annual = 100 * terms.loc[observed].groupby(years).sum(min_count=industries.nunique())
    comparison = pd.DataFrame({'1980–2000': annual.loc[1981:2000].mean(),
                               '2000–2019': annual.loc[2001:2019].mean()})
    comparison['Slowdown difference'] = comparison['1980–2000'] - comparison['2000–2019']
    print('\nPaper less gross-output Domar benchmark (percentage points per year)')
    print(comparison.to_string(float_format=lambda rate: f'{rate:.6f}'))


def write_domar_benchmark(panel, value_added_results, destination):
    """Compare the two accounts in annual log percentage points."""
    amounts = panel.pivot(index='year', columns='naics',
                          values=['gross_output', 'va', 'gross_output_tfp', 'tfp']).sort_index()
    if not np.isfinite(amounts).all().all() or (amounts <= 0).any().any():
        raise ValueError('Domar weights and growth require positive observations in every cell')

    # An industry's weight is its sales divided by the whole sample's GDP.
    # Intermediate sales count, so these weights need not sum to one.
    weights = amounts['gross_output'].div(amounts['va'].sum(axis=1), axis=0)
    midpoint = weights.rolling(2).mean()
    growth = 100 * np.log(amounts['gross_output_tfp']).diff()
    periods = list(value_added_results)
    benchmark = {}
    paper = {}
    for start, end in periods:
        active = slice(start + 1, end)
        changes = growth.loc[active]
        initial = weights.loc[start]
        within = changes.mul(initial).sum(axis=1)
        reweighting = ((midpoint.loc[active] - initial) * changes).sum(axis=1)
        total = (midpoint.loc[active] * changes).sum(axis=1)
        np.testing.assert_allclose(within + reweighting, total, atol=1e-12, rtol=0)
        benchmark[start, end] = [within.mean(), reweighting.mean(), total.mean()]

        # The paper's annual output includes a zero at the opening endpoint.
        annual = value_added_results[start, end].set_index('year').loc[active].mean() * 100
        paper[start, end] = [annual['productivity'], annual['baumol'],
                             annual['capital'] + annual['labor'], annual['total']]

    comparison = pd.concat([
        pd.DataFrame(benchmark, index=['Within industries', 'Changing Domar weights', 'Total']),
        pd.DataFrame(paper, index=['Within industries', 'Changing value-added shares',
                                   'Net factor weighting adjustment', 'Total']),
    ], keys=['Gross-output Domar benchmark', 'Value-added baseline'])
    before, after = (1980, 2000), (2000, 2019)
    comparison.columns = [f'{start}--{end}' for start, end in periods]
    comparison['Slowdown'] = comparison['1980--2000'] - comparison['2000--2019']

    # Use the same weights on both sides of 2000 to isolate industry growth changes.
    def annual_industry_growth(period):
        start, end = period
        return growth.loc[start + 1:end].mean()

    industry_slowdown = annual_industry_growth(before) - annual_industry_growth(after)
    total_slowdown = benchmark[before][-1] - benchmark[after][-1]
    common = {year: weights.loc[year].dot(industry_slowdown) for year in (1980, 2000)}
    va_shares = amounts['va'].div(amounts['va'].sum(axis=1), axis=0)
    va_growth = 100 * np.log(amounts['tfp']).diff()
    va_slowdown = va_growth.loc[1981:2000].mean() - va_growth.loc[2001:2019].mean()
    va_common = {year: va_shares.loc[year].dot(va_slowdown) for year in (1980, 2000)}
    slower_count = int((industry_slowdown > 0).sum())

    lines = [
        r'\begin{table}[htbp]', r'\centering', r'\begin{threeparttable}',
        r'\caption{Gross-output and value-added productivity growth}',
        r'\label{tab:tfp_decomposition_domar}', r'\small\setlength{\tabcolsep}{3.5pt}',
        r'\begin{tabular}{l' + 'r' * len(comparison.columns) + '}',
        r'\hline\hline', ' & ' + ' & '.join(comparison.columns) + r' \\',
    ]
    for title, rows in comparison.groupby(level=0, sort=False):
        lines.extend([r'\hline', rf'\multicolumn{{{len(rows.columns) + 1}}}{{l}}{{\textit{{{title}}}}} \\'])
        for label, values in rows.droplevel(0).iterrows():
            lines.append(label + ' & ' + ' & '.join(f'{v:.3f}' for v in values) + r' \\')
    lines += [
        r'\hline\hline', r'\end{tabular}', r'\begin{tablenotes}[flushleft]', r'\footnotesize',
        r'\item \textit{Note}. Mean annual log growth and contributions in percentage points for 39 industries. '
        r'Slowdown is 1980--2000 less 2000--2019, calculated before rounding. '
        r'Domar weights divide nominal industry gross output by total sample value added. '
        r'Annual weights average adjacent years. Within-industry contributions fix weights at each period start.',
        rf'\item Holding one set of Domar weights across both periods gives a within-industry slowdown '
        rf'of {common[1980]:.2f} points with 1980 weights and {common[2000]:.2f} with 2000 weights. '
        rf'With common value-added shares the corresponding declines are {va_common[1980]:.2f} and {va_common[2000]:.2f} points. '
        rf'Gross-output productivity growth slowed in {slower_count} of {len(industry_slowdown)} industries.',
        r"\item \textit{Source}. Statistics Canada, table 36-10-0217-01, and the paper's value-added accounts.",
        r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}',
    ]
    destination.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(comparison.to_string(float_format=lambda rate: f'{rate:.6f}'))
    for year, contribution in common.items():
        print(f'Common {year} weights: {contribution:.6f} pp '
              f'({contribution / total_slowdown:.1%} of the Domar slowdown)')
    print(f'Gross-output productivity growth slowed in {slower_count} of {len(industry_slowdown)} industries.')
