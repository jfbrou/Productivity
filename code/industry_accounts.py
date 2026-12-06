"""Canadian source panel and shared industry growth-accounting identities."""

import numpy as np
import pandas as pd
from stats_can import StatsCan

industry_to_naics = {
    'Accommodation and food services [72]': '72',
    'Administrative and support, waste management and remediation services [56]': '56',
    'Arts, entertainment and recreation [71]': '71',
    'Beverage and tobacco product manufacturing [312]': '312',
    'Chemical manufacturing [325]': '325',
    'Clothing, Leather and allied product manufacturing': '315-316',
    'Computer and electronic product manufacturing [334]': '334',
    'Construction [23]': '23',
    'Crop and animal production': '111-112',
    'Electrical equipment, appliance and component manufacturing [335]': '335',
    'Fabricated metal product manufacturing [332]': '332',
    'Finance, insurance, real estate and renting and leasing': '52-53',
    'Fishing, hunting and trapping [114]': '114',
    'Food manufacturing [311]': '311',
    'Forestry and logging [113]': '113',
    'Furniture and related product manufacturing [337]': '337',
    'Health care and social assistance (except hospitals)': '62',
    'Information and cultural industries [51]': '51',
    'Machinery manufacturing [333]': '333',
    'Mining (except oil and gas) [212]': '212',
    'Miscellaneous manufacturing [339]': '339',
    'Non-metallic mineral product manufacturing [327]': '327',
    'Oil and gas extraction [211]': '211',
    'Other services (except public administration) [81]': '81',
    'Paper manufacturing [322]': '322',
    'Petroleum and coal products manufacturing [324]': '324',
    'Plastics and rubber products manufacturing [326]': '326',
    'Primary metal manufacturing [331]': '331',
    'Printing and related support activities [323]': '323',
    'Professional, scientific and technical services [54]': '54',
    'Retail trade [44-45]': '44-45',
    'Support activities for agriculture and forestry [115]': '115',
    'Support activities for mining and oil and gas extraction [213]': '213',
    'Textile and textile product mills': '313-314',
    'Transportation and warehousing [48-49]': '48-49',
    'Transportation equipment manufacturing [336]': '336',
    'Utilities [221]': '221',
    'Wholesale trade [41]': '41',
    'Wood product manufacturing [321]': '321'
}


def load_canadian_panel(data_dir):
    # Retrieve the data from Table 36-10-0217-01
    df = StatsCan(data_folder=data_dir).table_to_df('36-10-0217-01')

    # Drop several sectors and industries
    drop_list = [
        'Agriculture, forestry, fishing and hunting [11]',
        'Mining and oil and gas extraction [21]',
        'Electric power generation, transmission and distribution [2211]',
        'Natural gas distribution, water and other systems',
        'Manufacturing [31-33]',
        'Air, rail, water and scenic and sightseeing transportation and support activities for transportation',
        'Truck transportation [484]',
        'Transit and ground passenger transportation [485]',
        'Pipeline transportation [486]',
        'Postal service and couriers and messengers',
        'Warehousing and storage [493]',
        'Motion picture and sound recording industries [512]',
        'Broadcasting, telecommunications, publishing industries and other information services',
        'Administrative and support services [561]',
        'Waste management and remediation services [562]',
        'Educational services (except universities)',
        'Repair and maintenance [811]',
        'Religious, grant-making, civic, and professional and similar organizations [813]',
        'Personal and laundry services and private households'
    ]
    df = df[~df['North American Industry Classification System (NAICS)'].isin(drop_list)]

    # Keep the relevant variables
    relevant_vars = [
        'Multifactor productivity based on value-added',
        'Multifactor productivity based on gross output',
        'Gross output',
        'Real gross output',
        'Cost of intermediate inputs',
        'Intermediate inputs',
        'Labour input',
        'Capital input',
        'Gross domestic product (GDP)',
        'Real gross domestic product (GDP)',
        'Labour compensation',
        'Hours worked',
        'Capital cost'
    ]
    df = df[df['Multifactor productivity and related variables'].isin(relevant_vars)]

    # Reshape the DataFrame
    df = df.pivot_table(index=['North American Industry Classification System (NAICS)', 'REF_DATE'],
                        columns='Multifactor productivity and related variables',
                        values='VALUE').reset_index().rename_axis(None, axis=1)

    # Rename the columns
    df = df.rename(columns={
        'North American Industry Classification System (NAICS)': 'industry',
        'REF_DATE': 'date',
        'Multifactor productivity based on value-added': 'tfp',
        'Multifactor productivity based on gross output': 'gross_output_tfp',
        'Gross output': 'gross_output',
        'Real gross output': 'real_gross_output',
        'Cost of intermediate inputs': 'intermediate_cost',
        'Intermediate inputs': 'intermediates',
        'Labour input': 'labor',
        'Capital input': 'capital',
        'Gross domestic product (GDP)': 'va',
        'Real gross domestic product (GDP)': 'real_va',
        'Labour compensation': 'labor_cost',
        'Hours worked': 'hours',
        'Capital cost': 'capital_cost'
    })

    # Recode the date column to year
    df['year'] = df['date'].dt.year
    df = df.drop(columns=['date'])
    df = df[df['year'] < 2020]

    # Map the industry to the NAICS code
    df['naics'] = df['industry'].map(industry_to_naics)
    df = df.sort_values(['naics', 'year']).reset_index(drop=True)
    if df['naics'].isna().any() or df.duplicated(['naics', 'year']).any():
        raise ValueError('Invalid industry-year keys in the productivity data')
    core = df[['tfp', 'va', 'real_va', 'capital', 'labor', 'hours', 'capital_cost', 'labor_cost']]
    counts = df.groupby('year')['naics'].size()
    if not (counts.eq(39).all() and counts.index.tolist() == list(range(1961, 2020))
            and np.isfinite(core.to_numpy()).all() and (core > 0).all().all()):
        raise ValueError('Expected 39 industries with positive productivity inputs in every year, 1961–2019')
    return df


def average_consecutive(values, industries):
    return values.groupby(industries).transform(lambda series: series.rolling(2).mean())


def prepare_scope(panel, suffix, excluded, *, network=False):
    scope = panel.loc[~panel['naics'].isin(excluded)].copy()
    for denominator, weight in [('va', 'b'), ('capital_cost', 'omega_k'), ('labor_cost', 'omega_l')]:
        share = scope[denominator] / scope.groupby('year')[denominator].transform('sum')
        scope[weight] = average_consecutive(share, scope['naics'])
        if denominator == 'va':
            scope['base_share'] = share
    capital_share = scope['capital_cost'] / (scope['capital_cost'] + scope['labor_cost'])
    scope['alpha_k'] = average_consecutive(capital_share, scope['naics'])
    scope['alpha_l'] = 1 - scope['alpha_k']

    if network:
        weight_k, weight_l = scope[f'lambda_k{suffix}'], scope[f'lambda_l{suffix}']
    else:
        capital_cost = scope.groupby('year')['capital_cost'].transform('sum')
        labor_cost = scope.groupby('year')['labor_cost'].transform('sum')
        weight_k = average_consecutive(capital_cost / (capital_cost + labor_cost), scope['naics'])
        weight_l = 1 - weight_k
    weights = pd.concat([weight_k, weight_l], axis=1).loc[scope['year'] > scope['year'].min()]
    if not ((weights > 0).all().all() and np.allclose(weights.sum(axis=1), 1)):
        raise ValueError(f'Invalid aggregate factor weights for sample {suffix!r}, network={network}')

    scope['capital_adjustment'] = (
        scope['b'] * scope['alpha_k'] - scope['omega_k'] * weight_k
    ) * scope['capital_growth']
    scope['labor_adjustment'] = (
        scope['b'] * scope['alpha_l'] - scope['omega_l'] * weight_l
    ) * scope['labor_growth']

    # Check the decomposition against observed value-added growth and the
    # published industry MFP series, allowing for rounding of source indices.
    observed = (scope['b'] * scope['real_va_growth']
                - weight_k * scope['omega_k'] * scope['capital_growth']
                - weight_l * scope['omega_l'] * scope['labor_growth'])
    accounting = scope['b'] * scope['tfp_growth'] + scope['capital_adjustment'] + scope['labor_adjustment']
    residual = (observed - accounting).groupby(scope['year']).sum(min_count=1).abs().max()
    if residual > 5e-5:
        raise ValueError(f'Sector MFP does not reconcile with observed value added: {residual:.3g}')
    return scope


def industry_terms(scope, start, end):
    base = scope.loc[scope['year'] == start].set_index('naics')['base_share']
    active = scope.loc[scope['year'].between(start + 1, end)].copy()
    fixed = active['naics'].map(base)
    active['within'] = fixed * active['tfp_growth']
    active['between'] = (active['b'] - fixed) * active['tfp_growth']
    active['total'] = active[['within', 'between', 'capital_adjustment', 'labor_adjustment']].sum(axis=1)
    return active


def annual_decomposition(scope, start, end):
    annual = industry_terms(scope, start, end).groupby('year')[
        ['within', 'between', 'capital_adjustment', 'labor_adjustment', 'total']
    ].sum(min_count=1)
    annual = annual.rename(columns={'within': 'productivity', 'between': 'baumol',
                                    'capital_adjustment': 'capital', 'labor_adjustment': 'labor'})
    return annual.reindex(range(start, end + 1), fill_value=0).reset_index()


def network_weights(transactions, gross_output, factor_cost, selected):
    """Solve cost-based Domar weights for the specified industry boundary."""
    FACTORS = ['capital', 'labor']
    internal = transactions.loc[selected, selected]
    # Domestic sales outside the retained production network are boundary demand.
    demand = gross_output.loc[selected] - internal.sum(axis=1)
    costs = pd.concat([internal.T, factor_cost.loc[selected, FACTORS]], axis=1)
    total_cost = costs.sum(axis=1)
    if not np.isfinite(costs.to_numpy()).all() or (total_cost <= 0).any():
        raise ValueError('Missing or nonpositive network costs')
    omega = costs.div(total_cost, axis=0)
    omega = omega.reindex(index=[*selected, *FACTORS], fill_value=0)
    b = demand.reindex(omega.index, fill_value=0)
    if not np.isfinite(b.to_numpy()).all() or b.sum() <= 0:
        raise ValueError('Network boundary sales are invalid')
    b = b / b.sum()
    if b.min() < -1e-12:
        raise ValueError('Domestic intermediate sales exceed measured output')
    system = np.eye(len(omega)) - omega.to_numpy().T
    weights = pd.Series(np.linalg.solve(system, b), index=omega.index)
    if not np.allclose(system @ weights, b, atol=1e-12):
        raise ValueError('Network solve failed its residual check')
    if not np.isclose(weights[FACTORS].sum(), 1, atol=1e-12) or (weights[FACTORS] <= 0).any():
        raise ValueError('Network factor weights must be positive and sum to one')
    return weights
