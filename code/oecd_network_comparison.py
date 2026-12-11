"""Compare national and OECD domestic networks on common Canadian and U.S. accounts."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bilateral_industries import CANADA_GROUPS, US_GROUPS
from europe_industries import EU_GROUPS, NORTH_TO_EU, OECD_SECTIONS, national_weight_pair
from industry_accounts import load_canadian_panel, network_weights, prepare_scope
from us_comparison import DATA, ROOT, TABLES, US_FIELDS, matched_panel, rates, write_table
from us_network import us_network_matrices

YEARS = range(1995, 2020)
BREAKS = (2000, 2004)
SPECS = {'cost_35': 'Factor costs, 35 groups', 'cost_europe': 'Factor costs, 12 groups',
         'national_35': 'National network, 35 groups', 'national_europe': 'National network, 12 groups',
         'oecd_europe': 'OECD network, 12 groups'}


def oecd_capital_weights(archive, country, panel, *, sections=OECD_SECTIONS, fx=None):
    groups = sorted(panel.naics.unique())
    if not set(groups).issubset(sections.values()):
        raise ValueError('Unmapped industries in the OECD comparison')
    if fx is None and country == 'CAN':
        fx = pd.read_csv(archive.open('cad_per_usd.csv'), index_col='year').cad_per_usd
    if fx is None and country != 'USA':
        raise ValueError('National currency units per USD required')
    weights = {}
    for year in sorted(panel.year.unique()):
        table = pd.read_csv(archive.open(f'{country}{year}.csv'), index_col='supplier')
        output = table.pop('output')
        if not table.index.equals(table.columns) or len(table) != 50:
            raise ValueError('Incomplete OECD domestic flow matrix')
        mapping = {code: sections[code[0]] for code in table.index if code[0] in sections}
        if set(mapping.values()) != set(sections.values()) or len(mapping) != 46:
            raise ValueError('Incomplete OECD market-industry coverage')
        flows = table.groupby(mapping).sum().T.groupby(mapping).sum().T
        gross = output.groupby(mapping).sum()
        costs = panel.loc[panel.year == year].set_index('naics')[['capital_cost', 'labor_cost']]
        costs.columns = ['capital', 'labor']
        if fx is not None:
            costs = costs / fx.loc[year]  # National currency millions to ICIO USD millions.
        weights[year] = network_weights(flows, gross, costs, groups).capital
    return pd.Series(weights)


def compare(raw, key, mapping, country, ca_weights, archive):
    coarse_mapping = {i: NORTH_TO_EU[group] for i, group in mapping.items()}
    fine = matched_panel(raw, key, mapping)
    coarse = matched_panel(raw, key, coarse_mapping)
    fine = fine[fine.year.isin(YEARS)]
    coarse = coarse[coarse.year.isin(YEARS)]
    totals = fine.groupby('year')[['va', 'capital_cost', 'labor_cost']].sum()
    np.testing.assert_allclose(totals, coarse.groupby('year')[totals.columns].sum())
    if country == 'CAN':
        shares = pd.read_csv(ca_weights).set_index('year')
    else:
        shares = pd.DataFrame(national_weight_pair(*parts)
                              for parts in us_network_matrices(DATA, fine, start=1995)).set_index('year')
    shares['oecd_europe'] = oecd_capital_weights(archive, country, coarse)
    shares['cost_35'] = shares['cost_europe'] = totals.capital_cost / (totals.capital_cost + totals.labor_cost)
    if (not shares.index.equals(pd.Index(YEARS)) or not np.isfinite(shares).all().all()
            or not ((shares > 0) & (shares < 1)).all().all()):
        raise ValueError(f'Invalid annual capital weights for {country}')
    midpoint = shares.rolling(2).mean()
    periods = {}
    for spec in SPECS:
        panel = fine if spec.endswith('_35') else coarse
        if spec.startswith('cost'):
            scope = prepare_scope(panel, '', set())
        else:
            share = midpoint[spec].rename('lambda_k')
            inputs = panel.join(share, on='year', validate='many_to_one')
            inputs['lambda_l'] = 1 - inputs.lambda_k
            scope = prepare_scope(inputs, '', set(), network=True)
        for split in BREAKS:
            pre, post = rates(scope, 1995, split), rates(scope, split, 2019)
            periods[spec, split] = pd.DataFrame({'pre': pre, 'post': post, 'drop': pre - post})
    for network, cost in [('national_35', 'cost_35'), ('national_europe', 'cost_europe'),
                          ('oecd_europe', 'cost_europe')]:
        for split in BREAKS:
            np.testing.assert_allclose(periods[network, split].loc[['productivity', 'baumol']],
                                       periods[cost, split].loc[['productivity', 'baumol']], atol=1e-12)
    # Holding industries fixed, raising the capital weight changes measured TFP
    # by that weight shift times aggregate labor growth less capital growth.
    baseline = prepare_scope(coarse, '', set())
    factor_growth_gap = (baseline.omega_l * baseline.labor_growth
                         - baseline.omega_k * baseline.capital_growth).groupby(baseline.year).sum()
    effect = 100 * (midpoint.oecd_europe - midpoint.national_europe) * factor_growth_gap
    for split in BREAKS:
        expected = [effect.loc[1996:split].mean(), effect.loc[split + 1:2019].mean()]
        difference = periods['oecd_europe', split] - periods['national_europe', split]
        np.testing.assert_allclose(difference.loc['total', ['pre', 'post']], expected, atol=1e-12)
    return midpoint, periods


def write_results(results):
    weights, growth = [], []
    for country, (midpoint, periods) in results.items():
        weights.append((country, None))
        for name in ('cost_europe', 'national_35', 'national_europe', 'oecd_europe'):
            series = 100 * midpoint[name]
            spans = [(1995, 2019), (1995, 2000), (2000, 2019), (1995, 2004), (2004, 2019)]
            weights.append((SPECS[name], [series.loc[a + 1:b].mean() for a, b in spans]))
        for split in BREAKS:
            growth.append((f'{country}, {split} break', None))
            for spec, label in SPECS.items():
                parts = periods[spec, split]
                values = [parts.loc['total', 'pre'], parts.loc['total', 'post'], *parts['drop']]
                growth.append((label, values))
                print(country, split, spec, *(f'{item:.6f}' for item in values), sep='\t')
    write_table(TABLES / 'oecd_factor_weights.tex', 'Capital weights in the matched production accounts',
                'tab:oecd_factor_weights', ['1995--2019', '1995--2000', '2000--19', '1995--2004', '2004--19'],
                weights, 'Percent. Each entry averages the adjacent-year midpoint weights used for annual '
                'growth. The labor weight is 100 minus the capital weight. The factor-cost share is identical '
                'for both industry classifications.')
    write_table(TABLES / 'oecd_slowdowns.tex', 'Productivity slowdowns with national and OECD networks',
                'tab:oecd_slowdowns', ['Pre', 'Post', 'Within', 'Shares', 'Capital', 'Labor', 'Drop'],
                growth, 'Annual log percentage points. Pre and post are average total TFP growth before '
                'and after the break. Within, shares, capital and labor decompose the drop (pre less post). '
                'Each period uses its opening GDP shares. The 1995 observation anchors the first annual change.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oecd', type=Path, default=DATA / 'oecd_icio_2025/blocks.zip')
    parser.add_argument('--canada-weights', type=Path, help='Optional cache from io_can.py --europe-comparison')
    args = parser.parse_args()
    with TemporaryDirectory() as work, ZipFile(args.oecd) as archive:
        ca_weights = args.canada_weights
        if ca_weights is None:
            ca_weights = Path(work) / 'canada.csv'
            subprocess.run([sys.executable, str(ROOT / 'code/io_can.py'), '--europe-comparison',
                            '--output', str(ca_weights)], check=True)
        ca = load_canadian_panel(DATA)
        us = pd.read_excel(DATA / 'us_production_accounts.xlsx', sheet_name='Data_44Ind_1947to2023')
        results = {'Canada': compare(ca, 'naics', CANADA_GROUPS, 'CAN', ca_weights, archive),
                   'United States': compare(us.rename(columns=US_FIELDS), 'industry_id', US_GROUPS,
                                            'USA', ca_weights, archive)}
    write_results(results)


if __name__ == '__main__':
    main()
