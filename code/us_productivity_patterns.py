"""Trace the post-2000 U.S.–Canada growth difference in the matched production accounts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bilateral_industries import CANADA_GROUPS, CROSSWALK, US_GROUPS
from industry_accounts import industry_terms, load_canadian_panel, prepare_scope
from us_comparison import DATA, ROOT, US_FIELDS, matched_panel

PERIODS = [(1996, 2000), (2001, 2004), (2005, 2007), (2008, 2009),
           (2001, 2009), (2010, 2014), (2015, 2019), (2010, 2019), (2001, 2019)]
DIRECT = {code for code, ca, us, _ in CROSSWALK if len(ca.split()) == len(us.split()) == 1}


def productivity_measures(raw, key, mapping):
    panel = matched_panel(raw, key, mapping)
    data = industry_terms(prepare_scope(panel, '', set()), 1995, 2019).set_index(['year', 'naics']).sort_index()
    assert data.index.is_unique and data.groupby(level='year').size().eq(len(CROSSWALK)).all()

    # Source hours are available as indices. Each of these groups has one source industry
    # in each country, so no cross-industry hours weights or comparable index levels are needed.
    source = raw.assign(group=raw[key].astype(str).map(mapping))
    source = source[source.group.isin(DIRECT) & source.year.between(1995, 2019)]
    source = source.set_index(['year', 'group']).sort_index().rename_axis(['year', 'naics'])
    logged = np.log(source.hours)
    hours_growth = logged.groupby(level='naics').diff().dropna()
    direct = data.loc[data.index.get_level_values('naics').isin(DIRECT)]
    pd.testing.assert_index_equal(direct.index, hours_growth.index, exact=False)
    hourly = pd.DataFrame({
        'Output per hour': direct.real_va_growth - hours_growth,
        'Capital deepening': direct.alpha_k * (direct.capital_growth - hours_growth),
        'Labour composition': direct.alpha_l * (direct.labor_growth - hours_growth),
        'TFP': direct.tfp_growth,
    })
    np.testing.assert_allclose(hourly['Output per hour'], hourly.iloc[:, 1:].sum(axis=1), atol=1e-12)
    if 'LPVA' in source:
        # The U.S. workbook rounds each of the three indices to four decimal places.
        half_unit = 0.00005
        bound = half_unit * (1 + source.LPVA + source.hours) + half_unit**2
        assert ((source.LPVA * source.hours - source.real_va).abs() <= bound).all()
    return 100 * data[['total', 'tfp_growth']], 100 * hourly


def gap_figure(cumulative, sectors):
    path = ROOT / 'figures/us_canada_gap_since_2000.pdf'
    with plt.rc_context({'font.family': 'serif', 'font.serif': ['Palatino'], 'text.usetex': True,
                         'font.size': 10}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.8), gridspec_kw={'width_ratios': [1, 1.12]})
        fig.subplots_adjust(left=0.065, right=0.98, top=0.85, bottom=0.28, wspace=0.65)
        blue, green = '#002855', '#007c61'
        left.set_title('Cumulative U.S. growth lead', loc='left')
        left.plot(cumulative.index, cumulative, color=blue, lw=2)
        for year in [2007, 2009, 2019]:
            value = cumulative.loc[year]
            left.scatter(year, value, color=blue, s=18, clip_on=False)
            left.annotate(f'{value:.1f}', (year, value), xytext=(-3, 6), textcoords='offset points',
                          color=blue, ha='right' if year == 2019 else 'center')
        left.set(xlim=(2000, 2019), xticks=[2000, 2005, 2009, 2014, 2019], yticks=[0, 4, 8, 12, 16],
                 ylabel='Log points since 2000')
        left.axhline(0, color='0.6', lw=0.7)
        right.set_title('Contributions to the annual U.S. lead', loc='left')
        y = np.arange(len(sectors))
        for i, (period, color) in enumerate(zip(sectors, (blue, green))):
            right.barh(y + (i - 0.5) * 0.36, sectors[period], height=0.34, color=color, label=period)
        right.set_yticks(y, sectors.index)
        right.invert_yaxis()
        right.set(xlabel='Percentage points per year', xticks=[-0.4, 0, 0.4, 0.8])
        right.axvline(0, color='0.45', lw=0.7)
        right.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.49, -0.24))
        for ax in (left, right):
            ax.spines[['top', 'right']].set_visible(False)
        left.grid(axis='y', alpha=0.16)
        fig.text(0.065, 0.025, 'Sources: Statistics Canada 36-10-0217-01 and Elbadri--Vizcaino U.S. production accounts. '
                 'Value-added TFP, 35 matched industries.', fontsize=8)
        fig.savefig(path, transparent=True, metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)


def main():
    plt.switch_backend('Agg')
    ca, ca_hourly = productivity_measures(load_canadian_panel(DATA), 'naics', CANADA_GROUPS)
    us_source = pd.read_excel(DATA / 'us_production_accounts.xlsx', sheet_name='Data_44Ind_1947to2023')
    us, us_hourly = productivity_measures(us_source.rename(columns={**US_FIELDS, 'HRS_QI': 'hours'}),
                                          'industry_id', US_GROUPS)
    pd.testing.assert_index_equal(ca.index, us.index, exact=False)
    hourly_gap = us_hourly - ca_hourly
    annual = pd.DataFrame({c: frame.total.groupby(level='year').sum() for c, frame in [('CA', ca), ('US', us)]})
    lead = annual.US - annual.CA
    cumulative = pd.concat([pd.Series({2000: 0.0}), lead.loc[2001:].cumsum()])
    print('Cumulative U.S. TFP growth lead in log points')
    print(cumulative.loc[[2000, 2004, 2007, 2009, 2014, 2019]].round(3).to_string())

    broad = {'51': 'Information', '52-53': 'Finance and real estate', '54': 'Professional services',
             '48-49': 'Transport and warehousing'}
    for code, *_ in CROSSWALK:
        if code.startswith('3'):
            broad[code] = 'Manufacturing'
        if code in ('211', '212', '213'):
            broad[code] = 'Mining, oil and gas'
    group = [broad.get(code, 'Other industries') for code in us.index.get_level_values('naics')]
    by_sector = (us.total - ca.total).groupby([us.index.get_level_values('year'), group]).sum().unstack()
    np.testing.assert_allclose(by_sector.sum(axis=1), lead, atol=1e-12)
    sectors = pd.DataFrame({f'{s}--{e}': by_sector.loc[s:e].mean() for s, e in [(2001, 2009), (2010, 2019)]})
    sectors = sectors.loc[['Mining, oil and gas', 'Manufacturing', 'Information', 'Professional services',
                           'Transport and warehousing', 'Finance and real estate', 'Other industries']]
    print('Contributions to the annual U.S. TFP growth lead (pp)')
    print(sectors.round(3).to_string())

    rows = []
    for first, last in PERIODS:
        industry_gap = (us.tfp_growth - ca.tfp_growth).loc[first:last].groupby(level='naics').mean()
        by_industry = hourly_gap.loc[first:last].groupby(level='naics').mean()
        assert len(by_industry) == len(DIRECT) and len(industry_gap) == len(CROSSWALK)
        rows.append((f'{first}-{last}', *annual.loc[first:last].mean(), lead.loc[first:last].mean(),
                     (industry_gap > 0).sum(), (by_industry['Output per hour'] > 0).sum()))
        if (first, last) in [(2001, 2009), (2010, 2019)]:
            print(f'{first}-{last} annual U.S. lead, by source of output-per-hour growth (pp)')
            print(by_industry.loc[['211', '334', '51', '54', '48-49', '44-45']].round(3).to_string())
    print(pd.DataFrame(rows, columns=['Years', 'CA TFP', 'US TFP', 'US lead', 'US faster TFP / 35',
                                      'US faster output per hour / 30']).round(3).to_string(index=False))
    gap_figure(cumulative, sectors)


if __name__ == '__main__':
    main()
