import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib import rc
from stats_can import StatsCan

from gross_output_domar import reconcile_domar, write_domar_benchmark

parser = argparse.ArgumentParser(description="Run the industry productivity accounts.")
parser.add_argument('--domar-only', action='store_true',
                    help='Generate only the gross-output comparison table.')
args = parser.parse_args()

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / 'data'
FIG_DIR = ROOT_DIR / 'figures'
TAB_DIR = ROOT_DIR / 'tables'

sc = StatsCan(data_folder=DATA_DIR)

# Set the figures' font
rc('font', **{'family': 'serif', 'serif': ['Palatino']})
rc('text', usetex=True)

# Define my color palette
palette = ['#002855', '#26d07c', '#ff585d', '#f3d03e', '#0072ce', '#eb6fbd', '#00aec7', '#888b8d']

# Define a dictionary to map industry names to their corresponding NAICS codes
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

########################################################################
# Prepare the Table 36-10-0217-01 Statistics Canada data               # 
########################################################################

# Retrieve the data from Table 36-10-0217-01
df = sc.table_to_df('36-10-0217-01')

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

# Rescale the variables to 1961=100
df['tfp'] = df['tfp'] / df.loc[df['year'] == 1961, 'tfp'].values[0] * 100
df['real_va'] = df['real_va'] / df.loc[df['year'] == 1961, 'real_va'].values[0] * 100
df['capital'] = df['capital'] / df.loc[df['year'] == 1961, 'capital'].values[0] * 100
df['labor'] = df['labor'] / df.loc[df['year'] == 1961, 'labor'].values[0] * 100

# Calculate prices and wages
df['price'] = df['va'] / df['real_va']
df['wage'] = df['labor_cost'] / df['hours']
df['capital_price'] = df['capital_cost'] / df['capital']

PERIODS = [(1961, 2019), (1961, 1980), (1980, 2000), (2000, 2019)]
SCOPES = {'': set(), '_no_oge': {'211'}, '_no_stagnant': {'211', '212', '52-53'}}

df_lambda = pd.read_csv(DATA_DIR / 'lambda.csv', dtype={'naics': str})
df = df.merge(df_lambda, on=['naics', 'year'], how='left', validate='one_to_one')
for variable in ['tfp', 'capital', 'labor', 'real_va']:
    df[f'{variable}_growth'] = df.groupby('naics')[variable].transform(lambda x: np.log(x).diff())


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
    weights = pd.concat([weight_k, weight_l], axis=1).loc[scope['year'] > 1961]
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


scopes = {suffix: prepare_scope(df, suffix, excluded) for suffix, excluded in SCOPES.items()}
decompositions = {
    suffix: {period: annual_decomposition(scope, *period) for period in PERIODS}
    for suffix, scope in scopes.items()
}
network_decompositions = {}
for suffix, excluded in SCOPES.items():
    network_scope = prepare_scope(df, suffix, excluded, network=True)
    network_decompositions[suffix] = {
        period: annual_decomposition(network_scope, *period) for period in PERIODS
    }

df_1961_2019 = decompositions[''][1961, 2019]
df_1961_2019_no_oge = decompositions['_no_oge'][1961, 2019]

write_domar_benchmark(df, decompositions[''], TAB_DIR / 'tfp_decomposition_domar.tex')
if args.domar_only:
    reconcile_domar(scopes[''])
    raise SystemExit(0)


def tfp_indices(annual):
    total = annual['total'].cumsum()
    return 100 * np.exp(total), 100 * np.exp(total - annual['baumol'].cumsum())


total_index, fixed_index = tfp_indices(df_1961_2019)
no_oge_index, no_oge_fixed_index = tfp_indices(df_1961_2019_no_oge)
print(f'2019 fixed-composition TFP level gap: {100 * (fixed_index.iloc[-1] / total_index.iloc[-1] - 1):.6f}%')

########################################################################
# Plot the TFP Baumol effect                                           # 
########################################################################

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.plot(df_1961_2019['year'], total_index, label='Total', color=palette[0], linewidth=2)
ax.plot(df_1961_2019['year'], fixed_index, label='Without Baumol', color=palette[1], linewidth=2)

# Set the horizontal axis
ax.set_xlim(1961, 2019)
ax.set_xticks(range(1965, 2015 + 1, 5))
ax.set_xticklabels(range(1965, 2015 + 1, 5), fontsize=14)

# Set the vertical axis
ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=8))
ax.tick_params(axis='y', labelsize=14)
ax.set_ylabel('Aggregate TFP (1961=100)', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(frameon=False, fontsize=14)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'baumol.png', transparent=True, dpi=300)
plt.close()

########################################################################
# Plot the TFP Baumol effect without the oil and gas extraction        #
# industry                                                             # 
########################################################################

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.plot(df_1961_2019['year'], total_index, label='Total', color=palette[0], linewidth=2)
ax.plot(df_1961_2019['year'], fixed_index, label='Without Baumol', color=palette[1], linewidth=2)
ax.plot(df_1961_2019_no_oge['year'], no_oge_index, label=r'Total (without O\&G)', color=palette[0], linewidth=2, linestyle='dotted')
ax.plot(df_1961_2019_no_oge['year'], no_oge_fixed_index, label=r'Without Baumol (without O\&G)', color=palette[1], linewidth=2, linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(1961, 2019)
ax.set_xticks(range(1965, 2015 + 1, 5))
ax.set_xticklabels(range(1965, 2015 + 1, 5), fontsize=14)

# Set the vertical axis
ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=8))
ax.tick_params(axis='y', labelsize=14)
ax.set_ylabel('Aggregate TFP (1961=100)', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(frameon=False, fontsize=14)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'baumol_no_oge.png', transparent=True, dpi=300)
plt.close()

########################################################################
# Plot the first TFP decomposition                                     # 
########################################################################

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
components = 100 * df_1961_2019[['productivity', 'labor', 'baumol', 'capital']].cumsum()
years = df_1961_2019['year']
ax.stackplot(years, components.clip(lower=0).values.T, colors=palette[:4],
             labels=['Within-industry TFP', 'Labor weighting adjustment',
                     'Changing industry shares', 'Capital weighting adjustment'])
ax.stackplot(years, components.clip(upper=0).values.T, colors=palette[:4])
ax.plot(df_1961_2019['year'], components.sum(axis=1), color='white', linestyle='dotted',
        linewidth=1.5, label='Total',
        path_effects=[path_effects.withStroke(linewidth=2.5, foreground='#374151')])

ax.set_xlim(1961, 2019)
ax.set_xticks(range(1965, 2015 + 1, 5))
ax.tick_params(labelsize=13)
ax.set_ylabel('Cumulative contribution (log points)', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(frameon=False, fontsize=12)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)
# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'tfp_decomposition.png', transparent=True, dpi=300)
plt.close()

def write_decomposition_table(suffix, title, sample_note):
    results = {
        period: 100 * annual.drop(columns='year').sum() / (period[1] - period[0])
        for period, annual in decompositions[suffix].items()
    }
    labels = {
        'productivity': 'Within-industry TFP growth',
        'baumol': 'Changing industry shares',
        'capital': 'Capital weighting adjustment',
        'labor': 'Labor weighting adjustment',
        'total': 'Total',
    }
    lines = [
        r'\begin{table}[h]',
        r'\centering',
        r'\begin{threeparttable}',
        rf'\caption{{{title}}}',
        r'\begin{tabular}{lcccc}',
        r'\hline\hline',
        ' & ' + ' & '.join(f'{start}--{end}' for start, end in PERIODS) + r' \\',
        r'\hline',
    ]
    for column, label in labels.items():
        if column == 'total':
            lines.append(r'\hline')
        lines.append(label + ' & ' + ' & '.join(f'{results[period][column]:.2f}' for period in PERIODS) + r' \\')
    lines += [
        r'\hline\hline',
        r'\end{tabular}',
        r'\begin{tablenotes}[flushleft]',
        r'\footnotesize',
        r'\item \textit{Note}. Average annual log growth and contributions in percentage points. ' + sample_note,
        r'\end{tablenotes}',
        rf'\label{{tab:tfp_decomposition{suffix}}}',
        r'\end{threeparttable}',
        r'\end{table}',
    ]
    (TAB_DIR / f'tfp_decomposition{suffix}.tex').write_text('\n'.join(lines) + '\n')
    print(f'TFP decomposition {suffix or "full economy"}')
    print(pd.DataFrame(results).to_string(float_format=lambda rate: f'{rate:.6f}'))


write_decomposition_table('', 'TFP growth decomposition', 'Full 39-industry sample. Aggregate capital and labor weights are their shares of combined factor costs.')
write_decomposition_table('_no_oge', r'TFP growth decomposition excluding oil \& gas extraction',
                          'All value-added and factor-cost shares are computed within the retained industries.')
write_decomposition_table('_no_stagnant', r'TFP growth decomposition excluding oil \& gas extraction, mining, and F.I.R.E.',
                          'All value-added and factor-cost shares are computed within the retained industries.')

# Keep the alternative on the same observed output path in each sample.
network_rows = {}
for suffix, sample in [('', 'Full sample'), ('_no_oge', 'Excl. oil/gas'),
                       ('_no_stagnant', 'Excl. oil/gas, mining, F.I.R.E.')]:
    for name, accounts in [('Factor costs', decompositions), ('Network', network_decompositions)]:
        rates = {period: 100 * annual.set_index('year').iloc[1:].mean()
                 for period, annual in accounts[suffix].items()}
        drop = rates[1980, 2000] - rates[2000, 2019]
        network_rows[sample, name] = [rates[1980, 2000]['total'], rates[2000, 2019]['total'],
                                      drop['total'], drop['capital'], drop['labor']]
network_table = pd.DataFrame.from_dict(network_rows, orient='index',
    columns=['1980--2000', '2000--2019', 'Slowdown', 'Capital', 'Labor'])
network_table.index = pd.MultiIndex.from_tuples(network_table.index, names=['Industries', 'Weights'])
network_lines = [r'\begin{tabular}{llrrrrr}\hline\hline',
                 r'Sample & Weights & 1980--2000 & 2000--2019 & Slowdown & Capital & Labor \\ \hline']
for (sample, weights), row in network_table.iterrows():
    label = sample if weights == 'Factor costs' else ''
    network_lines.append(' & '.join([label, weights, *(f'{value:.3f}' for value in row)]) + r' \\')
network_lines.append(r'\hline\hline\end{tabular}')
(TAB_DIR / 'tfp_decomposition_network.tex').write_text(
    r'\begin{table}[htbp]\centering\begin{threeparttable}' + '\n'
    + r'\caption{Sensitivity to domestic input-output weights}\label{tab:tfp_network}' + '\n'
    + r'\footnotesize\setlength{\tabcolsep}{3pt}' + '\n' + '\n'.join(network_lines) + '\n'
    + r'\begin{tablenotes}[flushleft]\footnotesize\item Annual log percentage points. '
    + 'The first two numeric columns give mean TFP growth. Slowdown is the earlier rate less the later rate. '
    + 'Capital and labor give the contributions of the two weighting adjustments to that slowdown. '
    + 'Each pair uses the same industries, output, input volumes and within-industry TFP series.'
    + r'\end{tablenotes}\end{threeparttable}\end{table}' + '\n', encoding='utf-8')
print(network_table.to_string(float_format=lambda rate: f'{rate:.6f}'))


########################################################################

# Define a mapping for the industry labels
label_map = {
    'Accommodation and food services [72]': 'Accommodation and food services',
    'Administrative and support, waste management and remediation services [56]': 'Admin. and supp., waste mgmt. and remediation services',
    'Arts, entertainment and recreation [71]': 'Arts, entertainment and recreation',
    'Beverage and tobacco product manufacturing [312]': 'Beverage and tobacco product manuf.',
    'Chemical manufacturing [325]': 'Chemical manuf.',
    'Clothing, Leather and allied product manufacturing': 'Clothing, leather and allied product manuf.',
    'Computer and electronic product manufacturing [334]': 'Computer and electronic product manuf.',
    'Construction [23]': 'Construction', 
    'Crop and animal production': 'Crop and animal production',
    'Electrical equipment, appliance and component manufacturing [335]': 'Electrical equip., appliance and component manuf.',
    'Fabricated metal product manufacturing [332]': 'Fabricated metal product manuf.',
    'Finance, insurance, real estate and renting and leasing': 'F.I.R.E.',
    'Fishing, hunting and trapping [114]': 'Fishing, hunting and trapping', 
    'Food manufacturing [311]': 'Food manuf.',
    'Forestry and logging [113]': 'Forestry and logging',
    'Furniture and related product manufacturing [337]': 'Furniture and related product manuf.',
    'Health care and social assistance (except hospitals)': 'Health care and social assistance',
    'Information and cultural industries [51]': 'Information and cultural industries',
    'Machinery manufacturing [333]': 'Machinery manuf.',
    'Mining (except oil and gas) [212]': 'Mining',
    'Miscellaneous manufacturing [339]': 'Miscellaneous manuf.',
    'Non-metallic mineral product manufacturing [327]': 'Non-metallic mineral product manuf.',
    'Oil and gas extraction [211]': 'Oil and gas extract.',
    'Other services (except public administration) [81]': 'Other services',
    'Paper manufacturing [322]': 'Paper manuf.',
    'Petroleum and coal products manufacturing [324]': 'Petroleum and coal products manuf.',
    'Plastics and rubber products manufacturing [326]': 'Plastics and rubber products manuf.',
    'Primary metal manufacturing [331]': 'Primary metal manuf.',
    'Printing and related support activities [323]': 'Printing and related supp. activities',
    'Professional, scientific and technical services [54]': 'Professional, scientific and technical services',
    'Retail trade [44-45]': 'Retail trade',
    'Support activities for agriculture and forestry [115]': 'Supp. activities for agriculture and forestry',
    'Support activities for mining and oil and gas extraction [213]': 'Supp. activities for mining and oil and gas extract.',
    'Textile and textile product mills': 'Textile and textile product mills',
    'Transportation and warehousing [48-49]': 'Transportation and warehousing',
    'Transportation equipment manufacturing [336]': 'Transportation equip. manuf.', 
    'Utilities [221]': 'Utilities',
    'Wholesale trade [41]': 'Wholesale trade', 
    'Wood product manufacturing [321]': 'Wood product manuf.'
}

df_i = industry_terms(scopes[''], 1961, 2019)
df_i['industry'] = df_i['industry'].map(label_map)
df_i = df_i.loc[df_i['year'] > 1961, ['year', 'naics', 'industry', 'within', 'between', 'capital_adjustment', 'labor_adjustment', 'total']]
df_i = df_i.groupby('naics', as_index=False).agg({'within': 'sum', 'between': 'sum', 'capital_adjustment': 'sum', 'labor_adjustment': 'sum', 'total': 'sum', 'industry': lambda x: x.unique()[0]})
df_i = df_i.sort_values(by='total', ascending=False)

# Calculate the growth rates of TFP and value added
df_tfp = df.loc[(df['year'] == 1961) | (df['year'] == 2019), ['industry', 'tfp', 'va']]
df_tfp.loc[:, ['tfp', 'va']] = df_tfp.groupby('industry', as_index=False)[['tfp', 'va']].transform(lambda x: np.log(x).diff() / (2019 - 1961))
df_tfp = df_tfp.dropna(subset=['tfp', 'va'])
df_tfp['industry'] = df_tfp['industry'].map(label_map)
df_i = pd.merge(df_i, df_tfp[['industry', 'tfp', 'va']], on='industry', how='left')

# Initialize the figure
fig, ax = plt.subplots(figsize=(10, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.bar(df_i['industry'], 100 * df_i['total'], color=palette[1], linewidth=0.5, edgecolor='k')

# Set the horizontal axis
ax.tick_params(axis='x', labelrotation=90)

# Set the vertical axis
ax.yaxis.set_major_locator(plt.MultipleLocator(2))
ax.tick_params(axis='y', labelsize=14)
ax.set_ylabel('Cumulative contribution (log points)', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.savefig(FIG_DIR / 'tfp_contribution_industry.png', transparent=True, dpi=300, bbox_inches='tight')
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(10, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.bar(df_i['industry'], df_i['tfp'], color=palette[1], linewidth=0.5, edgecolor='k')

# Set the horizontal axis
ax.tick_params(axis='x', labelrotation=90)

# Set the vertical axis
ax.set_ylim(-0.02, 0.04)
ax.set_yticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_yticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_ylabel('TFP growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.savefig(FIG_DIR / 'tfp_growth_industry.png', transparent=True, dpi=300, bbox_inches='tight')
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(10, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.bar(df_i['industry'], df_i['va'], color=palette[1], linewidth=0.5, edgecolor='k')

# Set the horizontal axis
ax.tick_params(axis='x', labelrotation=90)

# Set the vertical axis
ax.set_ylim(0, 0.12)
ax.set_yticks(np.arange(0, 0.12 + 0.01, 0.02))
ax.set_yticklabels([str(x) + r'\%' for x in range(0, 12 + 1, 2)], fontsize=14)
ax.set_ylabel('Nominal GDP growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.savefig(FIG_DIR / 'va_growth_industry.png', transparent=True, dpi=300, bbox_inches='tight')
plt.close()

# Calculate the growth rates of TFP for the early and late periods
df_tfp_early = df.loc[(df['year'] == 1961) | (df['year'] == 1980), ['industry', 'tfp']]
df_tfp_early.loc[:, 'tfp_early'] = df_tfp_early.groupby('industry', as_index=False)[['tfp']].transform(lambda x: np.log(x).diff() / (1980 - 1961))
df_tfp_early = df_tfp_early.dropna(subset=['tfp_early'])
df_tfp_early['industry'] = df_tfp_early['industry'].map(label_map)
df_tfp_late = df.loc[(df['year'] == 2000) | (df['year'] == 2019), ['industry', 'tfp']]
df_tfp_late.loc[:, 'tfp_late'] = df_tfp_late.groupby('industry', as_index=False)[['tfp']].transform(lambda x: np.log(x).diff() / (2019 - 2000))
df_tfp_late = df_tfp_late.dropna(subset=['tfp_late'])
df_tfp_late['industry'] = df_tfp_late['industry'].map(label_map)
df_tfp_periods = pd.merge(df_tfp_early[['industry', 'tfp_early']], df_tfp_late[['industry', 'tfp_late']], on='industry', how='inner')
df_tfp_periods['tfp_change'] = df_tfp_periods['tfp_late'] - df_tfp_periods['tfp_early']
df_tfp_periods = df_tfp_periods.sort_values(by='tfp_change', ascending=False)

# Initialize the figure
fig, ax = plt.subplots(figsize=(10, 5))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.bar(df_tfp_periods['industry'], df_tfp_periods['tfp_change'], color=palette[1], linewidth=0.5, edgecolor='k')

# Set the horizontal axis
ax.tick_params(axis='x', labelrotation=90)

# Set the vertical axis
ax.set_ylim(-0.06, 0.03)
ax.set_yticks(np.arange(-0.06, 0.03 + 0.001, 0.01))
ax.set_yticklabels([str(x) + r'\%' for x in range(-6, 3 + 1, 1)], fontsize=14)
ax.set_ylabel('Change in TFP growth (p.p.)', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.savefig(FIG_DIR / 'tfp_growth_change_industry.png', transparent=True, dpi=300, bbox_inches='tight')
plt.close()

########################################################################
# Plot TFP growth against several variables by industry                #
########################################################################

# Only keep the relevant years and columns
df_tfp = df.loc[(df['year'] == 1961) | (df['year'] == 2019), ['year', 'naics', 'tfp', 'va', 'real_va', 'price', 'wage', 'capital_price']]

# Calculate the growth rates
df_tfp.loc[:, ['tfp', 'va', 'real_va', 'price', 'wage', 'capital_price']] = df_tfp.groupby('naics', as_index=False)[['tfp', 'va', 'real_va', 'price', 'wage', 'capital_price']].transform(lambda x: np.log(x).diff() / (2019 - 1961))
df_tfp = df_tfp.dropna(subset=['tfp', 'va', 'real_va', 'price', 'wage', 'capital_price'])

# Calculate the average capital and labor costs
df_cost = df.loc[:, ['year', 'naics', 'capital_cost', 'labor_cost']]
df_cost['alpha_k'] = df_cost['capital_cost'] / (df_cost['capital_cost'] + df_cost['labor_cost'])
df_cost['alpha_l'] = df_cost['labor_cost'] / (df_cost['capital_cost'] + df_cost['labor_cost'])
df_cost = df_cost.groupby('naics', as_index=False).agg({'alpha_k': 'mean', 'alpha_l': 'mean'})
df_tfp = pd.merge(df_tfp, df_cost, on='naics', how='left')

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['va'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['va'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(0, 0.12)
ax.set_yticks(np.arange(0, 0.12 + 0.01, 0.02))
ax.set_yticklabels([str(x) + r'\%' for x in range(0, 12 + 1, 2)], fontsize=14)
ax.set_ylabel('Annual GDP growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Identify the oil and gas extraction industry
position_211 = (df_tfp.loc[df_tfp['naics'] == '211', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '211', 'va'].values[0])
ax.text(position_211[0] + 0.003, position_211[1] - 0.02, 'Oil and gas extract.', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_211[0] + 0.003, position_211[1] - 0.0175), xytext=position_211, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the computer and electronic product manufacturing industry
position_334 = (df_tfp.loc[df_tfp['naics'] == '334', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '334', 'va'].values[0])
ax.text(position_334[0] + 0.002, position_334[1] + 0.015, 'Computer and electronic\nproduct manufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_334[0] + 0.002, position_334[1] + 0.01), xytext=position_334, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the arts, entertainment and recreation industry
position_71 = (df_tfp.loc[df_tfp['naics'] == '71', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '71', 'va'].values[0])
ax.text(position_71[0] + 0.0065, position_71[1] + 0.02, 'Arts, entertainment\nand recreation', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_71[0] + 0.0065, position_71[1] + 0.015), xytext=position_71, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the wood product manufacturing industry
position_321 = (df_tfp.loc[df_tfp['naics'] == '321', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '321', 'va'].values[0])
ax.text(position_321[0] + 0.0075, position_321[1] - 0.025, 'Wood product\nmanufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_321[0] + 0.0075, position_321[1] - 0.02), xytext=position_321, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the FIRE industry
position_52_53 = (df_tfp.loc[df_tfp['naics'] == '52-53', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '52-53', 'va'].values[0])
ax.text(position_52_53[0] + 0.0075, position_52_53[1] + 0.01, 'FIRE', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_52_53[0] + 0.0075, position_52_53[1] + 0.0075), xytext=position_52_53, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'va_tfp_growth.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['real_va'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['real_va'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(-0.04, 0.08)
ax.set_yticks(np.arange(-0.04, 0.08 + 0.01, 0.02))
ax.set_yticklabels([str(x) + r'\%' for x in range(-2, 10 + 1, 2)], fontsize=14)
ax.set_ylabel('Annual real GDP growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Identify the oil and gas extraction industry
position_211 = (df_tfp.loc[df_tfp['naics'] == '211', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '211', 'real_va'].values[0])
ax.text(position_211[0] + 0.004, position_211[1] - 0.025, 'Oil and gas extract.', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_211[0] + 0.004, position_211[1] - 0.0225), xytext=position_211, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the computer and electronic product manufacturing industry
position_334 = (df_tfp.loc[df_tfp['naics'] == '334', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '334', 'real_va'].values[0])
ax.text(position_334[0] + 0.002, position_334[1] + 0.02, 'Computer and electronic\nproduct manufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_334[0] + 0.002, position_334[1] + 0.015), xytext=position_334, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the arts, entertainment and recreation industry
position_71 = (df_tfp.loc[df_tfp['naics'] == '71', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '71', 'real_va'].values[0])
ax.text(position_71[0] + 0.0065, position_71[1] + 0.025, 'Arts, entertainment\nand recreation', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_71[0] + 0.0065, position_71[1] + 0.02), xytext=position_71, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the wood product manufacturing industry
position_321 = (df_tfp.loc[df_tfp['naics'] == '321', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '321', 'real_va'].values[0])
ax.text(position_321[0] + 0.0075, position_321[1] - 0.02, 'Wood product\nmanufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_321[0] + 0.0075, position_321[1] - 0.015), xytext=position_321, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the FIRE industry
position_52_53 = (df_tfp.loc[df_tfp['naics'] == '52-53', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '52-53', 'real_va'].values[0])
ax.text(position_52_53[0] + 0.005, position_52_53[1] + 0.015, 'FIRE', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_52_53[0] + 0.0035, position_52_53[1] + 0.0135), xytext=position_52_53, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'real_va_tfp_growth.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['price'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['price'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(0, 0.07)
ax.set_yticks(np.arange(0, 0.07 + 0.01, 0.01))
ax.set_yticklabels([str(x) + r'\%' for x in range(0, 7 + 1, 1)], fontsize=14)
ax.set_ylabel('Annual price growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Identify the oil and gas extraction industry
position_211 = (df_tfp.loc[df_tfp['naics'] == '211', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '211', 'price'].values[0])
ax.text(position_211[0] + 0.0035, position_211[1] - 0.02, 'Oil and gas extract.', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_211[0] + 0.003, position_211[1] - 0.019), xytext=position_211, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the computer and electronic product manufacturing industry
position_334 = (df_tfp.loc[df_tfp['naics'] == '334', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '334', 'price'].values[0])
ax.text(position_334[0] - 0.014, position_334[1], 'Computer and electronic\nproduct manufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_334[0] - 0.006, position_334[1]), xytext=position_334, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the arts, entertainment and recreation industry
position_71 = (df_tfp.loc[df_tfp['naics'] == '71', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '71', 'price'].values[0])
ax.text(position_71[0] + 0.01, position_71[1] + 0.0075, 'Arts, entertainment\nand recreation', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_71[0] + 0.01, position_71[1] + 0.005), xytext=position_71, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the wood product manufacturing industry
position_321 = (df_tfp.loc[df_tfp['naics'] == '321', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '321', 'price'].values[0])
ax.text(position_321[0] + 0.01, position_321[1], 'Wood product\nmanufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_321[0] + 0.005, position_321[1]), xytext=position_321, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the FIRE industry
position_52_53 = (df_tfp.loc[df_tfp['naics'] == '52-53', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '52-53', 'price'].values[0])
ax.text(position_52_53[0] + 0.002, position_52_53[1] - 0.01, 'FIRE', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_52_53[0] + 0.002, position_52_53[1] - 0.0085), xytext=position_52_53, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'price_tfp_growth.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['wage'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['wage'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(0.02, 0.09)
ax.set_yticks(np.arange(0.02, 0.09 + 0.01, 0.01))
ax.set_yticklabels([str(x) + r'\%' for x in range(2, 9 + 1, 1)], fontsize=14)
ax.set_ylabel('Annual wage growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Identify the oil and gas extraction industry
position_211 = (df_tfp.loc[df_tfp['naics'] == '211', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '211', 'wage'].values[0])
ax.text(position_211[0] + 0.004, position_211[1] - 0.015, 'Oil and gas extract.', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_211[0] + 0.004, position_211[1] - 0.0135), xytext=position_211, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the computer and electronic product manufacturing industry
position_334 = (df_tfp.loc[df_tfp['naics'] == '334', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '334', 'wage'].values[0])
ax.text(position_334[0] + 0.001, position_334[1] + 0.01, 'Computer and electronic\nproduct manufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_334[0] + 0.001, position_334[1] + 0.0075), xytext=position_334, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the arts, entertainment and recreation industry
position_71 = (df_tfp.loc[df_tfp['naics'] == '71', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '71', 'wage'].values[0])
ax.text(position_71[0] + 0.0065, position_71[1] + 0.015, 'Arts, entertainment\nand recreation', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_71[0] + 0.0065, position_71[1] + 0.0125), xytext=position_71, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the wood product manufacturing industry
position_321 = (df_tfp.loc[df_tfp['naics'] == '321', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '321', 'wage'].values[0])
ax.text(position_321[0] + 0.005, position_321[1] - 0.015, 'Wood product\nmanufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_321[0] + 0.005, position_321[1] - 0.0125), xytext=position_321, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the FIRE industry
position_52_53 = (df_tfp.loc[df_tfp['naics'] == '52-53', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '52-53', 'wage'].values[0])
ax.text(position_52_53[0] + 0.005, position_52_53[1] + 0.01, 'FIRE', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_52_53[0] + 0.005, position_52_53[1] + 0.009), xytext=position_52_53, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'wage_tfp_growth.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['capital_price'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['capital_price'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(-0.01, 0.07)
ax.set_yticks(np.arange(-0.01, 0.07 + 0.01, 0.01))
ax.set_yticklabels([str(x) + r'\%' for x in range(-1, 7 + 1, 1)], fontsize=14)
ax.set_ylabel('Annual capital price growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Identify the oil and gas extraction industry
position_211 = (df_tfp.loc[df_tfp['naics'] == '211', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '211', 'capital_price'].values[0])
ax.text(position_211[0] + 0.0035, position_211[1] + 0.015, 'Oil and gas extract.', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_211[0] + 0.003, position_211[1] + 0.014), xytext=position_211, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the computer and electronic product manufacturing industry
position_334 = (df_tfp.loc[df_tfp['naics'] == '334', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '334', 'capital_price'].values[0])
ax.text(position_334[0], position_334[1] + 0.01, 'Computer and electronic\nproduct manufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_334[0], position_334[1] + 0.0075), xytext=position_334, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the arts, entertainment and recreation industry
position_71 = (df_tfp.loc[df_tfp['naics'] == '71', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '71', 'capital_price'].values[0])
ax.text(position_71[0] + 0.0075, position_71[1] + 0.005, 'Arts, entertainment\nand recreation', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_71[0] + 0.0075, position_71[1] + 0.0025), xytext=position_71, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the wood product manufacturing industry
position_321 = (df_tfp.loc[df_tfp['naics'] == '321', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '321', 'capital_price'].values[0])
ax.text(position_321[0] + 0.009, position_321[1] + 0.01, 'Wood product\nmanufacturing', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_321[0] + 0.009, position_321[1] + 0.0075), xytext=position_321, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Identify the FIRE industry
position_52_53 = (df_tfp.loc[df_tfp['naics'] == '52-53', 'tfp'].values[0], df_tfp.loc[df_tfp['naics'] == '52-53', 'capital_price'].values[0])
ax.text(position_52_53[0] + 0.01, position_52_53[1] - 0.005, 'FIRE', fontsize=12, color='k', ha='center', va='center')
ax.annotate('', xy=(position_52_53[0] + 0.0085, position_52_53[1] - 0.0045), xytext=position_52_53, arrowprops=dict(arrowstyle='->', color='k', lw=1), zorder=1)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'capital_price_tfp_growth.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['alpha_k'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['alpha_k'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(0, 1)
ax.set_yticks(np.arange(0, 1 + 0.01, 0.2))
ax.set_yticklabels([str(x) + r'\%' for x in range(0, 100 + 1, 20)], fontsize=14)
ax.set_ylabel('Average capital cost share', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'capital_share_tfp_growth.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp['tfp'], df_tfp['alpha_l'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, zorder=3)

# Plot the OLS regression line
slope, intercept = np.polyfit(df_tfp['tfp'], df_tfp['alpha_l'], 1)
x = np.linspace(-0.02, 0.04, 100)
y = slope * x + intercept
ax.plot(x, y, color=palette[0], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.02, 0.04)
ax.set_xticks(np.arange(-0.02, 0.04 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-2, 4 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(0, 1)
ax.set_yticks(np.arange(0, 1 + 0.01, 0.2))
ax.set_yticklabels([str(x) + r'\%' for x in range(0, 100 + 1, 20)], fontsize=14)
ax.set_ylabel('Average labor cost share', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'labor_share_tfp_growth.png', transparent=True, dpi=300)
plt.close()

########################################################################
# Plot TFP growth against several variables across industries for the  #
# two periods of the analysis                                          # 
########################################################################

# Only keep the relevant years and columns
df_tfp_1 = df.loc[(df['year'] == 1961) | (df['year'] == 1980), ['year', 'naics', 'tfp', 'va', 'real_va', 'price', 'wage']]
df_tfp_2 = df.loc[(df['year'] == 1980) | (df['year'] == 2000), ['year', 'naics', 'tfp', 'va', 'real_va', 'price', 'wage']]
df_tfp_3 = df.loc[(df['year'] == 2000) | (df['year'] == 2019), ['year', 'naics', 'tfp', 'va', 'real_va', 'price', 'wage']]

# Calculate the growth rates
df_tfp_1.loc[:, ['tfp', 'va', 'real_va', 'price', 'wage']] = df_tfp_1.groupby('naics', as_index=False)[['tfp', 'va', 'real_va', 'price', 'wage']].transform(lambda x: np.log(x).diff() / (1980 - 1961))
df_tfp_1 = df_tfp_1.dropna(subset=['tfp', 'va', 'real_va', 'price', 'wage'])
df_tfp_2.loc[:, ['tfp', 'va', 'real_va', 'price', 'wage']] = df_tfp_2.groupby('naics', as_index=False)[['tfp', 'va', 'real_va', 'price', 'wage']].transform(lambda x: np.log(x).diff() / (2000 - 1980))
df_tfp_2 = df_tfp_2.dropna(subset=['tfp', 'va', 'real_va', 'price', 'wage'])
df_tfp_3.loc[:, ['tfp', 'va', 'real_va', 'price', 'wage']] = df_tfp_3.groupby('naics', as_index=False)[['tfp', 'va', 'real_va', 'price', 'wage']].transform(lambda x: np.log(x).diff() / (2019 - 2000))
df_tfp_3 = df_tfp_3.dropna(subset=['tfp', 'va', 'real_va', 'price', 'wage'])

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp_1['tfp'], df_tfp_1['va'], color=palette[0], edgecolor='k', linewidths=0.75, s=75, label='1961-1980')
ax.scatter(df_tfp_2['tfp'], df_tfp_2['va'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, label='1980-2000')
ax.scatter(df_tfp_3['tfp'], df_tfp_3['va'], color=palette[2], edgecolor='k', linewidths=0.75, s=75, label='2000-2019')

# Plot the OLS regression lines
x = np.linspace(-0.04, 0.07, 100)
slope_1, intercept_1 = np.polyfit(df_tfp_1['tfp'], df_tfp_1['va'], 1)
slope_2, intercept_2 = np.polyfit(df_tfp_2['tfp'], df_tfp_2['va'], 1)
slope_3, intercept_3 = np.polyfit(df_tfp_3['tfp'], df_tfp_3['va'], 1)
y_1 = slope_1 * x + intercept_1
y_2 = slope_2 * x + intercept_2
y_3 = slope_3 * x + intercept_3
ax.plot(x, y_1, color=palette[0], linestyle='dotted')
ax.plot(x, y_2, color=palette[1], linestyle='dotted')
ax.plot(x, y_3, color=palette[2], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.04, 0.07)
ax.set_xticks(np.arange(-0.04, 0.07 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-4, 7 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(-0.06, 0.18)
ax.set_yticks(np.arange(-0.06, 0.18 + 0.01, 0.04))
ax.set_yticklabels([str(x) + r'\%' for x in range(-6, 18 + 1, 4)], fontsize=14)
ax.set_ylabel('Annual GDP growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(loc='upper right', fontsize=14, frameon=False, markerscale=1.5, handlelength=1.5, handletextpad=0.5, borderpad=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'va_tfp_growth_period.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp_1['tfp'], df_tfp_1['real_va'], color=palette[0], edgecolor='k', linewidths=0.75, s=75, label='1961-1980')
ax.scatter(df_tfp_2['tfp'], df_tfp_2['real_va'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, label='1980-2000')
ax.scatter(df_tfp_3['tfp'], df_tfp_3['real_va'], color=palette[2], edgecolor='k', linewidths=0.75, s=75, label='2000-2019')

# Plot the OLS regression lines
x = np.linspace(-0.04, 0.07, 100)
slope_1, intercept_1 = np.polyfit(df_tfp_1['tfp'], df_tfp_1['real_va'], 1)
slope_2, intercept_2 = np.polyfit(df_tfp_2['tfp'], df_tfp_2['real_va'], 1)
slope_3, intercept_3 = np.polyfit(df_tfp_3['tfp'], df_tfp_3['real_va'], 1)
y_1 = slope_1 * x + intercept_1
y_2 = slope_2 * x + intercept_2
y_3 = slope_3 * x + intercept_3
ax.plot(x, y_1, color=palette[0], linestyle='dotted')
ax.plot(x, y_2, color=palette[1], linestyle='dotted')
ax.plot(x, y_3, color=palette[2], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.04, 0.07)
ax.set_xticks(np.arange(-0.04, 0.07 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-4, 7 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(-0.1, 0.14)
ax.set_yticks(np.arange(-0.1, 0.14 + 0.01, 0.04))
ax.set_yticklabels([str(x) + r'\%' for x in range(-10, 14 + 1, 4)], fontsize=14)
ax.set_ylabel('Annual real GDP growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(loc='lower right', fontsize=14, frameon=False, markerscale=1.5, handlelength=1.5, handletextpad=0.5, borderpad=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'real_va_tfp_growth_period.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp_1['tfp'], df_tfp_1['price'], color=palette[0], edgecolor='k', linewidths=0.75, s=75, label='1961-1980')
ax.scatter(df_tfp_2['tfp'], df_tfp_2['price'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, label='1980-2000')
ax.scatter(df_tfp_3['tfp'], df_tfp_3['price'], color=palette[2], edgecolor='k', linewidths=0.75, s=75, label='2000-2019')

# Plot the OLS regression lines
x = np.linspace(-0.04, 0.07, 100)
slope_1, intercept_1 = np.polyfit(df_tfp_1['tfp'], df_tfp_1['price'], 1)
slope_2, intercept_2 = np.polyfit(df_tfp_2['tfp'], df_tfp_2['price'], 1)
slope_3, intercept_3 = np.polyfit(df_tfp_3['tfp'], df_tfp_3['price'], 1)
y_1 = slope_1 * x + intercept_1
y_2 = slope_2 * x + intercept_2
y_3 = slope_3 * x + intercept_3
ax.plot(x, y_1, color=palette[0], linestyle='dotted')
ax.plot(x, y_2, color=palette[1], linestyle='dotted')
ax.plot(x, y_3, color=palette[2], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.04, 0.07)
ax.set_xticks(np.arange(-0.04, 0.07 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-4, 7 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(-0.04, 0.14)
ax.set_yticks(np.arange(-0.04, 0.14 + 0.01, 0.02))
ax.set_yticklabels([str(x) + r'\%' for x in range(-4, 14 + 1, 2)], fontsize=14)
ax.set_ylabel('Annual price growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(loc='upper right', fontsize=14, frameon=False, markerscale=1.5, handlelength=1.5, handletextpad=0.5, borderpad=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'price_tfp_growth_period.png', transparent=True, dpi=300)
plt.close()

# Initialize the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Set the background color of the figure to transparent
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

# Plot the data
ax.scatter(df_tfp_1['tfp'], df_tfp_1['wage'], color=palette[0], edgecolor='k', linewidths=0.75, s=75, label='1961-1980')
ax.scatter(df_tfp_2['tfp'], df_tfp_2['wage'], color=palette[1], edgecolor='k', linewidths=0.75, s=75, label='1980-2000')
ax.scatter(df_tfp_3['tfp'], df_tfp_3['wage'], color=palette[2], edgecolor='k', linewidths=0.75, s=75, label='2000-2019')

# Plot the OLS regression lines
x = np.linspace(-0.04, 0.07, 100)
slope_1, intercept_1 = np.polyfit(df_tfp_1['tfp'], df_tfp_1['wage'], 1)
slope_2, intercept_2 = np.polyfit(df_tfp_2['tfp'], df_tfp_2['wage'], 1)
slope_3, intercept_3 = np.polyfit(df_tfp_3['tfp'], df_tfp_3['wage'], 1)
y_1 = slope_1 * x + intercept_1
y_2 = slope_2 * x + intercept_2
y_3 = slope_3 * x + intercept_3
ax.plot(x, y_1, color=palette[0], linestyle='dotted')
ax.plot(x, y_2, color=palette[1], linestyle='dotted')
ax.plot(x, y_3, color=palette[2], linestyle='dotted')

# Set the horizontal axis
ax.set_xlim(-0.04, 0.07)
ax.set_xticks(np.arange(-0.04, 0.07 + 0.001, 0.01))
ax.set_xticklabels([str(x) + r'\%' for x in range(-4, 7 + 1, 1)], fontsize=14)
ax.set_xlabel('Annual TFP growth', fontsize=14)

# Set the vertical axis
ax.set_ylim(-0.04, 0.14)
ax.set_yticks(np.arange(-0.04, 0.14 + 0.01, 0.02))
ax.set_yticklabels([str(x) + r'\%' for x in range(-4, 14 + 1, 2)], fontsize=14)
ax.set_ylabel('Annual wage growth', fontsize=14, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.01)

# Remove the top and right axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

# Set the legend
ax.legend(loc='lower right', fontsize=14, frameon=False, markerscale=1.5, handlelength=1.5, handletextpad=0.5, borderpad=0.5)

# Add a note about the data source
ax.text(1, 1.01, 'Source: Statistics Canada', fontsize=10, color='k', ha='right', va='bottom', transform=ax.transAxes)

# Save and close the figure
fig.tight_layout()
fig.savefig(FIG_DIR / 'wage_tfp_growth_period.png', transparent=True, dpi=300)
plt.close()
