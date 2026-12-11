"""Apply the bilateral TFP accounting to EU KLEMS economies with the 2025 OECD ICIO."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bilateral_industries import CANADA_GROUPS, US_GROUPS
from europe_industries import NORTH_TO_EU
from industry_accounts import load_canadian_panel, prepare_scope
from international_industries import BASIC, FIXED_EURO, ISO, POOLED, network_mapping
from oecd_network_comparison import BREAKS, YEARS, oecd_capital_weights
from us_comparison import DATA, TABLES, US_FIELDS, aggregate_quantities, rates

INPUT = DATA / 'euklems_intanprod'
FIELDS = {'VA_CP': 'va', 'VA_Q': 'real_va', 'CAP': 'capital_cost', 'CAP_QI': 'capital',
          'LAB': 'labor_cost', 'LAB_QI': 'labor'}
VOLUMES = {'real_va': 'va', 'capital': 'capital_cost', 'labor': 'labor_cost'}
NAMES = list(FIELDS.values())
END = 2019


def load_klems(path):
    data = pd.read_csv(path, usecols=['geo_code', 'geo_name', 'nace_r2_code', 'year', 'var', 'value'])
    data = data[data.geo_code.isin(ISO) & data.year.isin(YEARS)]
    names = data.drop_duplicates('geo_code').set_index('geo_code').geo_name.to_dict()
    if set(names) != set(ISO):
        raise ValueError('Unexpected KLEMS country coverage')
    keep = data[data['var'].isin([*FIELDS, 'VAConTFP', 'VATFP_I'])]
    values = keep.pivot(index=['geo_code', 'nace_r2_code', 'year'], columns='var', values='value')
    return values.rename(columns=FIELDS).sort_index(), names


def exchange_rates(path):
    with path.open() as stream:
        _, observations = json.load(stream)
    frame = pd.DataFrame(observations)
    if not frame.indicator.map(lambda x: x['id']).eq('PA.NUS.FCRF').all():
        raise ValueError('Unexpected WDI exchange rate indicator')
    frame['year'] = frame.date.astype(int)
    rates = frame.pivot(index='year', columns='countryiso3code', values='value').loc[list(YEARS), list(ISO.values())]
    for iso, (adoption, old_units) in FIXED_EURO.items():
        rates.loc[rates.index < adoption, iso] /= old_units
    if not np.isfinite(rates).all().all() or (rates <= 0).any().any():
        raise ValueError('Invalid exchange rate')
    return rates


def source_options(group, parts):
    # Every alternative is a disjoint partition of exactly the same industries.
    options = [parts]
    if group in ('D-E', 'R-S'):
        options.append(tuple(group.split('-')))
    if group == 'J+M+N':
        options.append(('J', 'M', 'N'))
    return options


def available_groups(data, definition):
    levels = data[NAMES].unstack('year').reindex(columns=pd.MultiIndex.from_product([NAMES, YEARS]))
    positive = (np.isfinite(levels) & levels.gt(0)).T.groupby(level=1).all().T
    # Select one representation for an entire window, including its opening year.
    tail = positive.iloc[:, ::-1].cummin(axis=1).iloc[:, ::-1]
    available = {}
    for start in range(1995, END):
        mapping = {}
        for group, parts in definition.items():
            for members in source_options(group, parts):
                if tail[start].reindex(list(members), fill_value=False).all():
                    mapping.update(dict.fromkeys(members, group))
                    break
        available[start] = mapping
    return available


def make_panel(raw, mapping, start, end=END):
    selected = raw[raw.source.isin(mapping) & raw.year.between(start, end)].sort_values(['source', 'year']).copy()
    if selected.duplicated(['source', 'year']).any() or len(selected) != (end - start + 1) * len(mapping):
        raise ValueError('Unbalanced source panel')
    if not (np.isfinite(selected[NAMES]) & selected[NAMES].gt(0)).all().all():
        raise ValueError('Missing or non-positive input')
    selected['group'] = selected.source.map(mapping)
    p = aggregate_quantities(selected, 'source', VOLUMES).reset_index().rename(columns={'group': 'naics'})
    annual = p[p.year > start]
    if not np.isfinite(annual[['tfp_growth', 'labor_growth', 'capital_growth', 'real_va_growth']]).all().all():
        raise ValueError('Invalid group growth')
    return p


def accounting(panel, network):
    start = int(panel.year.min())
    end = int(panel.year.max())
    sums = panel.groupby('year')[['capital_cost', 'labor_cost']].sum()
    capital = pd.DataFrame({'factor_cost': sums.capital_cost / sums.sum(axis=1), 'oecd': network}).rolling(2).mean()
    net = panel.join(capital.oecd.rename('lambda_k'), on='year', validate='many_to_one')
    net['lambda_l'] = 1 - net.lambda_k
    base, alternative = prepare_scope(panel, '', set()), prepare_scope(net, '', set(), network=True)
    rows = []
    for split in BREAKS:
        if not start < split < end:
            continue
        for spec, scope in [('factor_cost', base), ('oecd', alternative)]:
            pre, post = rates(scope, start, split), rates(scope, split, end)
            row = dict(start=start, end=end, split=split, method=spec,
                       capital_weight=100 * capital[spec].mean(),
                       capital_weight_pre=100 * capital.loc[start+1:split, spec].mean(),
                       capital_weight_post=100 * capital.loc[split+1:end, spec].mean())
            for i in pre.index:
                row.update({i + '_pre': pre[i], i + '_post': post[i], i + '_drop': pre[i] - post[i]})
            np.testing.assert_allclose(row['total_drop'], sum(row[i+'_drop'] for i in ('productivity','baumol','capital','labor')), atol=1e-11)
            rows.append(row)
        for component in ('productivity', 'baumol'):
            np.testing.assert_allclose(rows[-2][component+'_drop'], rows[-1][component+'_drop'])
    return rows


def national_raw(country, extracts=None):
    if extracts is not None:
        stem, mapping = ('canada', CANADA_GROUPS) if country == 'Canada' else ('us', US_GROUPS)
        return pd.read_csv(extracts / f'{stem}.csv.gz', dtype={'source': str}), mapping
    if country == 'Canada':
        data = load_canadian_panel(DATA)
        return data.rename(columns={'naics':'source'}), CANADA_GROUPS
    data = pd.read_excel(DATA/'us_production_accounts.xlsx', sheet_name='Data_44Ind_1947to2023')
    data = data.rename(columns={**US_FIELDS, 'industry_id': 'source'})
    data['source'] = data.source.astype(str)
    return data, US_GROUPS


def national_panel(country_data, groups, start, pooled):
    data, mapping = country_data
    broad = {source: NORTH_TO_EU[group] for source, group in mapping.items()}
    if pooled:
        broad = {source: 'J+M+N' if g in ('N','J+M') else g for source,g in broad.items()}
    return make_panel(data, {k:g for k,g in broad.items() if g in groups}, start)


def coverage_windows(exact, pooled):
    """Retain the longest full-boundary windows and the most complete restricted comparisons."""
    windows = []
    full_starts = {}
    for label, options, count in [('exact12',exact,12), ('pooled11',pooled,11)]:
        start = next((s for s,m in options.items() if len(set(m.values())) == count), None)
        full_starts[label] = start
        if start is not None and start < max(BREAKS):
            windows.append((label, start, options[start]))
    # For economies with missing sectors, keep the largest observable subset of the
    # original 12 on the full dates first, then the best available window for each break.
    for split in BREAKS:
        if any(y == 1995 and y < split for y in full_starts.values()):
            continue
        for start in [1995, max(range(1995,split), key=lambda s: (len(set(exact[s].values())), -s))]:
            m = exact[start]
            groups = set(m.values())
            if 2 <= len(groups) < 12 and not any(w[1] == start and w[2] == m for w in windows):
                windows.append(('restricted', start, m))
    return windows, full_starts


def whole_economy(data, country):
    # The publisher expresses VAConTFP in annual log percentage points. It can be
    # observed even when the industry's input levels or the TFP index are missing.
    growth = data.xs('TOT', level='nace_r2_code').VAConTFP.reindex(YEARS)
    rows = []
    for split in BREAKS:
        # Preserve the original dates if available. Otherwise report the continuous
        # part of the pre-period and expose its actual length.
        missing = growth.loc[1996:END].isna()
        start = max([1995, *missing.index[missing]])
        if start < split:
            pre, post = growth.loc[start+1:split].mean(), growth.loc[split+1:END].mean()
            rows.append(dict(country=country,start=start,end=END,split=split,pre=pre,post=post,drop=pre-post))
    return rows


def run(inputs, extracts=None):
    data, names = load_klems(inputs/'productivity-klems-basic.csv.gz')
    fx = exchange_rates(inputs/'productivity-wdi-peers.json')
    national = {c:national_raw(c, extracts) for c in ['Canada','United States']}
    records, audits, totals, late, cache = [], [], [], [], {}
    with ZipFile(inputs/'productivity-icio-peers.zip') as peers, ZipFile(DATA/'oecd_icio_2025/blocks.zip') as north:
        def reference(country, start, groups, pooled):
            key = country, start, tuple(sorted(groups)), pooled
            if key not in cache:
                panel = national_panel(national[country], groups, start, pooled)
                iso = 'CAN' if country == 'Canada' else 'USA'
                weights = oecd_capital_weights(north, iso, panel, sections=network_mapping(pooled))
                cache[key] = accounting(panel, weights)
            return cache[key]

        for country in national:
            for label, definition in [('exact12', BASIC), ('pooled11', POOLED)]:
                for r in reference(country, 1995, definition, label == 'pooled11'):
                    records.append(dict(country=country, scope=label, groups=' '.join(sorted(definition)), **r))
        for code, iso in ISO.items():
            country = names[code]
            d = data.loc[code]
            totals.extend(whole_economy(d, country))
            options = available_groups(d, BASIC)
            pooled_options = available_groups(d, POOLED)
            windows, full = coverage_windows(options, pooled_options)
            audits.append(dict(country=country, exact12_start=full['exact12'], pooled11_start=full['pooled11'],
                               full_period_groups=' '.join(sorted(set(options[1995].values()))),
                               industry_inputs=d.drop(index='TOT', level='nace_r2_code').capital.notna().any()))
            if iso == 'USA':
                # Keep the paper's U.S. series. Also expose EU KLEMS U.S. as a separate source check.
                country = 'United States (EU KLEMS)'
            raw = d.reset_index().rename(columns={'nace_r2_code':'source'})
            if not windows:
                # Report growth separately for late starters. Prefer the full boundary
                # at the common 2008 opening, then the largest available boundary.
                candidates = [(s, label, m[s]) for s in range(2008, END)
                              for label, m in [('exact12',options), ('pooled11',pooled_options)]
                              if len(set(m[s].values())) >= 2]
                if candidates:
                    def priority(candidate):
                        s, label, mapping = candidate
                        covered = len(set(mapping.values()))
                        full_boundary = covered == (12 if label == 'exact12' else 11)
                        return (s == 2008, full_boundary, covered, -s)
                    opening, label, mapping = max(candidates, key=priority)
                    groups = sorted(set(mapping.values()))
                    p = make_panel(raw, mapping, opening)
                    ca = national_panel(national['Canada'], groups, opening, label == 'pooled11')
                    result = rates(prepare_scope(p, '', set()), opening, END)
                    ca_result = rates(prepare_scope(ca, '', set()), opening, END)
                    late.append(dict(country=country,start=opening,end=END,classification=label,
                                     groups=' '.join(groups),group_count=len(groups),
                                     matched_canada_total=ca_result.total,**result.to_dict()))
            for scope, start, mapping in windows:
                pooled = scope == 'pooled11'
                groups = sorted(set(mapping.values()))
                panel = make_panel(raw, mapping, start)
                weights = oecd_capital_weights(peers, iso, panel, sections=network_mapping(pooled), fx=fx[iso])
                benchmark = {(r['split'],r['method']):r['total_drop'] for r in reference('Canada',start,groups,pooled)}
                for r in accounting(panel, weights):
                    records.append(dict(country=country,scope=scope, groups=' '.join(groups),
                                        matched_canada_drop=benchmark[r['split'],r['method']], **r))
    return pd.DataFrame(records), pd.DataFrame(audits), pd.DataFrame(totals), pd.DataFrame(late)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=INPUT)
    parser.add_argument('--national-extracts', type=Path, help='Canadian and U.S. source levels for a portable run')
    parser.add_argument('--output', type=Path, default=INPUT / 'results')
    args = parser.parse_args()
    details, coverage, whole, late = run(args.inputs, args.national_extracts)
    from international_report import write_results
    write_results(args.output, details, coverage, whole, late)


if __name__ == '__main__':
    main()
