"""Write the international comparison tables from unrounded accounting results."""

import numpy as np


def write_results(output, details, coverage, whole, late):
    output.mkdir(parents=True, exist_ok=True)
    keys = ['country', 'scope', 'groups', 'start', 'end', 'split']
    base = details[details.method == 'factor_cost'].set_index(keys)
    network = details[details.method == 'oecd'].set_index(keys)
    if not base.index.is_unique or not base.index.equals(network.index):
        raise ValueError('Factor-cost and OECD results must match one-to-one')
    np.testing.assert_allclose(base.total_drop, base.total_pre - base.total_post)
    np.testing.assert_allclose(base.productivity_drop, network.productivity_drop)
    np.testing.assert_allclose(base.baumol_drop, network.baumol_drop)
    comp = base.assign(network_drop=network.total_drop,
                       network_minus_baseline=network.total_drop - base.total_drop,
                       network_minus_baseline_capital_weight=network.capital_weight - base.capital_weight).reset_index()
    for name, data in [('decompositions',details), ('comparison',comp), ('coverage',coverage),
                       ('whole_economy',whole), ('late_growth',late)]:
        data.to_csv(output / f'{name}.csv', index=False)

    peers = comp[comp.country != 'United States (EU KLEMS)']
    lines = ['# International productivity growth, 1995–2019', '',
             'Each slowdown is the pre-break minus post-break annual average TFP growth rate, in percentage points per year. Positive numbers indicate slower growth. The break year closes the first period. The estimates cover the matched market industries.', '']
    for scope, title in [('exact12','Original 12 industry groups'),('pooled11','11 groups with the same industry coverage')]:
        sample = peers[(peers.scope == scope) & (peers.start == 1995)]
        diff = sample.network_minus_baseline.abs().max()
        weight = sample.network_minus_baseline_capital_weight.abs().max()
        lines.extend([f'## {title}', '',
                      f'{sample.country.nunique()} economies. The largest absolute change from using OECD network weights is {diff:.3f} points in the slowdown and {weight:.2f} points in the average capital share.', '',
                      '| Country | 2000 slowdown | Within industries | 2004 slowdown | Within industries |',
                      '|---|---:|---:|---:|---:|'])
        for country, rows in sample.groupby('country'):
            y = rows.set_index('split')
            lines.append(f'| {country} | {y.at[2000,"total_drop"]:.2f} | {y.at[2000,"productivity_drop"]:.2f} | {y.at[2004,"total_drop"]:.2f} | {y.at[2004,"productivity_drop"]:.2f} |')
        lines.append('')
    full = peers[(peers.start == 1995) & peers.scope.isin(['exact12','pooled11'])].country.unique()
    lines.extend(['## Additional economies with shorter periods or fewer industries', '',
                  'Canada is recalculated for each row using the same industries and dates. Belgium has one annual observation before the 2000 break.', '',
                  '| Country | Opening | Groups | Break | Slowdown | Matched Canada |',
                  '|---|---:|---:|---:|---:|---:|'])
    extra = peers[~peers.country.isin(full)].drop_duplicates(['country','start','groups','split'])
    for r in extra.itertuples():
        if r.scope != 'pooled11':
            lines.append(f'| {r.country} | {r.start} | {len(r.groups.split())} | {r.split} | {r.total_drop:.2f} | {r.matched_canada_drop:.2f} |')
    lines.extend(['', '## Countries with only later industry growth', '',
                  'The factor-cost estimates below measure average growth during the available period. Each matched Canadian estimate uses the same period and industry groups.', '',
                  '| Country | Opening | End | Groups | Growth | Matched Canada |',
                  '|---|---:|---:|---:|---:|---:|'])
    for r in late.itertuples():
        lines.append(f'| {r.country} | {r.start} | {r.end} | {r.group_count} | {r.total:.2f} | {r.matched_canada_total:.2f} |')
    lines.extend(['', '## Coverage and methods', '',
                  'The coverage file lists all 30 EU KLEMS economies screened. Canada and the U.S. reference use the national panels. The EU KLEMS U.S. series is an additional source comparison. The 11-group comparison pools information, professional and administrative services. Industry growth uses real value added and capital and labour services. The within-industry column weights the industry TFP changes using the opening GDP shares of each subperiod. The factor-cost and OECD alternatives differ in their aggregate factor shares. These accounting contributions do not identify causes.', '',
                  'The whole-economy file reports published EU KLEMS TFP growth where available. It has a different industry boundary. The OECD network uses 2025 ICIO domestic transactions and annual currency conversion. Source vintages can differ across ICIO, KLEMS and the national accounts.', '',
                  'Sources include [EU KLEMS & INTANProd](https://euklems-intanprod-llee.luiss.it/download/), [OECD ICIO](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html) and [World Bank exchange rates](https://data.worldbank.org/indicator/PA.NUS.FCRF).',''])
    (output / 'report.md').write_text('\n'.join(lines))
