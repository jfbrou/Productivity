"""Extend the 1995–2019 comparison with national and Asia KLEMS accounts."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from additional_country_inputs import (ASIA_SHEETS, AU_GROUPS, INDIA, KOREA, MX_GROUPS, REST,
                                      TAIWAN, asian_workbook, australian, indian, mexican, russian)
from europe_industries import NORTH_TO_EU
from industry_accounts import industry_terms, prepare_scope
from international_comparison import (DATA, END, INPUT, accounting, available_groups, exchange_rates,
                                      load_klems, make_panel, national_raw)
from international_industries import ISO, POOLED, network_mapping
from oecd_network_comparison import oecd_capital_weights

START = 1995
EXTENSION = DATA/'additional_growth_accounts'
FULL, COMMON = 'pooled11', 'common9'
CORE = set(POOLED) - {'A','I'}


def pooled_group(group):
    return 'J+M+N' if group in ('J+M','N') else group


def run(inputs, output):
    output.mkdir(parents=True,exist_ok=True)
    data, names = load_klems(INPUT/'productivity-klems-basic.csv.gz')
    europe_fx = exchange_rates(INPUT/'productivity-wdi-peers.json')
    fx_data = pd.DataFrame(json.loads((inputs/'wdi.json').read_text())[1])
    if not fx_data.indicator.map(lambda r:r['id']).eq('PA.NUS.FCRF').all():
        raise ValueError('Expected WDI local currency per US dollar')
    fx = fx_data.assign(year=fx_data.date.astype(int)).pivot(index='year',columns='countryiso3code',values='value')
    for iso, file, series in [('TWN','twd.csv','AEXTAUS'), ('RUS','rub.csv','CCUSMA02RUA618N')]:
        rates = pd.read_csv(inputs/file, parse_dates=['observation_date'])
        fx[iso] = rates.set_index(rates.observation_date.dt.year)[series]
    fx = fx.reindex(index=range(START, END+1), columns=['AUS','MEX','KOR','TWN','IND','RUS'])
    if not np.isfinite(fx).all().all() or (fx <= 0).any().any():
        raise ValueError('Incomplete exchange rate data')

    panels = []
    for name in ['Canada','United States']:
        raw, mapping = national_raw(name)
        cross = {source:pooled_group(NORTH_TO_EU[group]) for source,group in mapping.items()}
        panels.append((name, 'CAN' if name == 'Canada' else 'USA', raw, cross, 'north'))
    panels.extend([('Australia','AUS',australian(inputs), {k:pooled_group(g) for k,g in AU_GROUPS.items()}, 'extension'),
                   ('Mexico','MEX',mexican(inputs), {k:pooled_group(g) for k,g in MX_GROUPS.items()}, 'extension')])
    for code, iso in ISO.items():
        if iso == 'USA':
            continue
        country = data.loc[code]
        mapping = available_groups(country, POOLED)[START]
        if CORE.issubset(mapping.values()):
            panels.append((names[code],iso,country.reset_index().rename(columns={'nace_r2_code':'source'}),
                           mapping,'europe'))

    rows = []
    full_panels = {}
    with (ZipFile(inputs/'network.zip') as extension, ZipFile(INPUT/'productivity-icio-peers.zip') as europe,
          ZipFile(DATA/'oecd_icio_2025/blocks.zip') as north):
        archives = {'north':north,'europe':europe,'extension':extension}
        def account(name, iso, raw, mapping, source, scope, end, sectors):
            panel = make_panel(raw,mapping,START,end)
            if scope == FULL:
                full_panels[name] = panel
            currency = None if source == 'north' else (europe_fx if source == 'europe' else fx)[iso]
            weights = oecd_capital_weights(archives[source],iso,panel,sections=sectors,fx=currency)
            for row in accounting(panel,weights):
                rows.append(dict(country=name, scope=scope, groups=' '.join(sorted(set(mapping.values()))),**row))

        for name,iso,raw,mapping,source in panels:
            for scope, groups in [(FULL, set(POOLED)),(COMMON, CORE)]:
                if groups.issubset(mapping.values()):
                    account(name,iso,raw,{s:g for s,g in mapping.items() if g in groups},source,scope,END,
                            network_mapping(True))
        taiwan = asian_workbook(inputs/'taiwan.xlsx',ASIA_SHEETS,1)
        histories = [('South Korea','KOR',asian_workbook(inputs/'korea.xlsx',ASIA_SHEETS,1),KOREA,2012),
                     ('Taiwan','TWN',taiwan,TAIWAN,2010),
                     ('India','IND',indian(inputs),INDIA,2009),
                     ('Russia','RUS',russian(inputs),KOREA,2016)]
        # Source and OECD classifications differ. Combine affected sectors before solving the network.
        _,_,can,can_groups,_ = panels[0]
        for name,iso,raw,mapping,end in histories:
            groups = set(mapping.values())
            def historical(g):
                return REST if REST in groups and g not in {'A','B','F','G','I','K+L'} else g
            sectors = {s:historical(g) for s,g in network_mapping(True).items()}
            ca_map = {k:historical(g) for k,g in can_groups.items() if historical(g) in groups}
            scope = f'historical_{iso}'
            account(name,iso,raw,mapping,'extension',scope,end,sectors)
            account('Canada','CAN',can,ca_map,'north',scope,end,sectors)

    details = pd.DataFrame(rows)
    # The archived Taiwanese real-estate capital index changes scale in 1999.
    # Preserve the calculation for inspection outside the country comparisons.
    diagnostics = details.scope.eq('historical_TWN')
    details[diagnostics].to_csv(output/'taiwan_diagnostic.csv',index=False)
    details = details[~diagnostics].copy()
    keys = ['country','scope','start','end','split']
    base = details[details.method=='factor_cost'].set_index(keys)
    net = details[details.method=='oecd'].set_index(keys)
    assert base.index.is_unique and base.index.equals(net.index)
    comp = base.assign(network_drop=net.total_drop, network_minus_baseline=net.total_drop-base.total_drop,
                       network_capital_weight=net.capital_weight).reset_index()
    old = pd.read_csv(INPUT/'results/comparison.csv')
    old = old[(old.scope==FULL)&(old.start==START)&~old.country.str.contains('EU KLEMS')].set_index(keys)
    new = base.loc[old.index]
    np.testing.assert_allclose(new[['total_drop','productivity_drop','capital_weight']],
                               old[['total_drop','productivity_drop','capital_weight']],atol=1e-10)
    ca = comp[comp.country=='Canada'].set_index(['scope','start','end','split'])
    comp = comp.join(ca.total_drop.rename('matched_canada_drop'),on=['scope','start','end','split'],
                     validate='many_to_one')
    assert comp.matched_canada_drop.notna().all()
    details.to_csv(output/'decompositions.csv',index=False)
    comp.to_csv(output/'comparison.csv',index=False)
    write_report(comp,output)
    write_peer_patterns(full_panels, comp[comp.scope == FULL], output)


def write_peer_patterns(panels, comparison, output):
    """Decompose each peer's annual growth lead over Canada in the same 11 groups."""
    terms = {}
    for country, panel in panels.items():
        scope = prepare_scope(panel, '', set())
        annual = industry_terms(scope, START, END).set_index(['year', 'naics']).sort_index()
        terms[country] = annual
        rates = 100 * annual.total.groupby(level='year').sum()
        for row in comparison[comparison.country == country].itertuples():
            np.testing.assert_allclose([rates.loc[:row.split].mean(), rates.loc[row.split+1:].mean()],
                                       [row.total_pre, row.total_post], atol=1e-10)

    ca = terms.pop('Canada')
    details = {}
    for country, peer in terms.items():
        pd.testing.assert_index_equal(ca.index, peer.index, exact=False)
        growth_gap = peer.tfp_growth - ca.tfp_growth
        share_gap = peer.b - ca.b
        # b is the midpoint GDP share for each annual growth observation.
        # The symmetric allocation splits the interaction between growth and shares equally.
        result = pd.DataFrame({
            'peer_tfp_pct': 100 * peer.tfp_growth, 'canada_tfp_pct': 100 * ca.tfp_growth,
            'peer_share': peer.b, 'canada_share': ca.b,
            'industry_growth_pp': 100 * (peer.b + ca.b) / 2 * growth_gap,
            'industry_mix_pp': 100 * (peer.tfp_growth + ca.tfp_growth) / 2 * share_gap,
            'mix_at_canada_growth_pp': 100 * ca.tfp_growth * share_gap,
            'mix_at_peer_growth_pp': 100 * peer.tfp_growth * share_gap,
            'factor_weight_pp': 100 * (peer.capital_adjustment - ca.capital_adjustment
                                        + peer.labor_adjustment - ca.labor_adjustment),
            'peer_contribution_pp': 100 * peer.total, 'canada_contribution_pp': 100 * ca.total,
        })
        result['gap_pp'] = result.peer_contribution_pp - result.canada_contribution_pp
        np.testing.assert_allclose(result.industry_growth_pp + result.industry_mix_pp + result.factor_weight_pp,
                                   result.gap_pp, atol=1e-11)
        details[country] = result
    annual = pd.concat(details, names=['peer']).rename_axis(index=['peer', 'year', 'industry'])
    annual.to_csv(output/'peer_industries_annual.csv')

    columns = ['canada_contribution_pp', 'peer_contribution_pp', 'industry_growth_pp',
               'industry_mix_pp', 'factor_weight_pp', 'gap_pp',
               'mix_at_canada_growth_pp', 'mix_at_peer_growth_pp']
    totals = annual[columns].groupby(level=['peer', 'year']).sum()
    periods = [(1996,2000), (2001,2004), (2005,2007), (2008,2009), (2010,2014),
               (2015,2019), (2010,2019), (2005,2019)]
    rows = []
    for first, last in periods:
        by_peer = totals.loc[(slice(None), slice(first, last)), :].groupby(level='peer').mean()
        row = by_peer.mean().rename({'canada_contribution_pp':'canada_growth_pct',
                                     'peer_contribution_pp':'mean_peer_growth_pct'})
        rows.append(dict(first_growth_year=first, last_growth_year=last, peers=len(by_peer),
                         median_peer_growth_pct=by_peer.peer_contribution_pp.median(), **row))
    pd.DataFrame(rows).to_csv(output/'peer_growth_periods.csv', index=False)


def write_report(comp,output):
    lines = ['# Additional countries in the industry productivity comparison','',
             'Slowdowns are the pre-break minus post-break average annual log TFP growth rates in percentage points. Positive numbers indicate slower growth. Within-industry contributions hold GDP shares fixed at the opening of each subperiod. Capital and labour weights use aggregate factor costs.','']
    for scope,title in [(FULL,'Matched market industries, 1995–2019'),(COMMON,'Common nine industries, 1995–2019')]:
        sample = comp[comp.scope==scope]
        lines += [f'## {title}', '',
                  f'{sample.country.nunique()} countries. Both break years use the same countries and activities. ' +
                  ('The common nine groups omit agriculture and accommodation and food services in every economy.'
                   if scope==COMMON else 'Information, professional and administrative services are pooled.'), '',
                  '| Country | 2000 slowdown | Within | 2004 slowdown | Within | 2005–19 growth |',
                  '|---|---:|---:|---:|---:|---:|']
        for country in sample[sample.split==2000].sort_values('total_drop',ascending=False).country:
            r = sample[sample.country==country].set_index('split')
            cells = [r.at[y,v] for y,v in [(2000,'total_drop'),(2000,'productivity_drop'),(2004,'total_drop'),
                                           (2004,'productivity_drop'),(2004,'total_post')]]
            lines.append('| '+country+' | '+' | '.join(f'{x:.2f}' for x in cells)+' |')
        lines += ['',f'The largest absolute change in a slowdown when using OECD network weights is {sample.network_minus_baseline.abs().max():.3f} points.','']
    lines += ['## Shorter historical comparisons', '',
              'Canada is recomputed over the same years and broad industries for each row. The shorter post-break periods give different weight to the global financial crisis.','',
              '| Country | End | Groups | Break | Slowdown | Within | Matched Canada |','|---|---:|---:|---:|---:|---:|---:|']
    for r in comp[comp.scope.str.startswith('historical') & (comp.country!='Canada')].itertuples():
        lines.append(f'| {r.country} | {r.end} | {len(r.groups.split())} | {r.split} | {r.total_drop:.2f} | {r.productivity_drop:.2f} | {r.matched_canada_drop:.2f} |')
    lines += ['', '## Comparability', '',
              'Australia uses years ending in June and India years ending in March. OECD tables and exchange rates are matched by ending year. Australian rental services exclude ownership of dwellings. ABS annual income shares split current industry factor income between capital and labour. Classifications align broadly at industry-group level.', '',
              'Mexican service volumes are recovered from INEGI gross-output growth contributions and midpoint income shares. INEGI assigns net production taxes to capital, includes corporate management with real estate and groups pipeline transport with oil extraction. The other-services group excludes private households. The OECD domestic block includes sales between the two Mexican producer types.', '',
              'The Korean comparison pools industries affected by changes in the older ISIC classification. The historical India comparison covers agriculture, mining, construction, trade and accommodation. Trade and construction have small classification differences across revisions. Both countries use the project’s residual computed from input and output series. The [Reserve Bank of India](https://www.rbi.org.in/Scripts/KLEMS.aspx) lists a newer release. The estimates here use the 2013 archived workbook.', '',
              'Russia uses the same seven groups as Korea. The December 2019 release provides industry labour and capital services through 2016. The publisher holds labour shares and parts of the capital calculation at 2014 values in the preliminary 2015–16 observations. The network uses annual average ruble exchange rates. [Russia KLEMS workbook](https://www.hse.ru/mirror/pubs/share/322620037.xlsx), [OECD exchange rates via FRED](https://fred.stlouisfed.org/series/CCUSMA02RUA618N).', '',
              'Taiwan is reported separately in taiwan_diagnostic.csv. Its Asia KLEMS real-estate capital-services index falls from 179.28 in 1998 to 8.54 in 1999, while nominal capital compensation rises. The archived workbook supplies no independent industry TFP index for this check. Its implied slowdown is unsuitable for the country rankings.', '',
              'Sources include [ABS productivity](https://www.abs.gov.au/statistics/industry/industry-overview/estimates-industry-multifactor-productivity/2023-24), [ABS national accounts](https://www.abs.gov.au/statistics/economy/national-accounts/australian-system-national-accounts/2023-24), [INEGI](https://www.inegi.org.mx/programas/ptf/2018/), [Asia KLEMS](https://www.asiaklems.net/data/archive.asp), [EU KLEMS](https://euklems-intanprod-llee.luiss.it/download/), [OECD ICIO](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html), [WDI](https://data.worldbank.org/indicator/PA.NUS.FCRF) and [Federal Reserve exchange rates](https://fred.stlouisfed.org/series/AEXTAUS).','']
    (output/'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=EXTENSION)
    parser.add_argument('--output',type=Path,default=EXTENSION/'results')
    parser.add_argument('--figures',type=Path,default=DATA.parent/'figures')
    args = parser.parse_args()
    run(args.inputs,args.output)
    from international_figure import plot_comparison
    args.figures.mkdir(parents=True,exist_ok=True)
    plot_comparison(args.output,args.figures,name='international_productivity_expanded',countries=14)
