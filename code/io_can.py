import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np
import pandas as pd
from stats_can import StatsCan

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / 'data'

parser = argparse.ArgumentParser(description='Rebuild the Canadian input-output weights.')
parser.add_argument('--output', type=Path, default=DATA_DIR / 'lambda.csv')
args = parser.parse_args()

sc = StatsCan(data_folder=DATA_DIR)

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

# Define a NAICS aggregation grouping for 2009-2012
naics_agg = {
    '11A': '111-112',
    '111': '111-112',
    '112': '111-112',
    '23A': '23',
    '23B': '23',
    '23C': '23',
    '23D': '23',
    '23E': '23',
    '31A': '313-314',
    '31B': '315-316',
    '410': '41',
    '411': '41',
    '412': '41',
    '413': '41',
    '414': '41',
    '415': '41',
    '416': '41',
    '417': '41',
    '418': '41',
    '419': '41',
    '4A0': '44-45',
    '441': '44-45',
    '442': '44-45',
    '443': '44-45',
    '444': '44-45',
    '445': '44-45',
    '446': '44-45',
    '447': '44-45',
    '448': '44-45',
    '451': '44-45',
    '452': '44-45',
    '453': '44-45',
    '454': '44-45',
    '48B': '48-49',
    '481': '48-49',
    '482': '48-49',
    '483': '48-49',
    '484': '48-49',
    '485': '48-49',
    '486': '48-49',
    '488': '48-49',
    '48A': '48-49',
    '49A': '48-49',
    '491': '48-49',
    '492': '48-49',
    '493': '48-49',
    '51A': '51',
    '51B': '51',
    '511': '51',
    '512': '51',
    '515': '51',
    '517': '51',
    '518': '51',
    '519': '51',
    '5A0': '52-53',
    '521': '52-53',
    '522': '52-53',
    '524': '52-53',
    '52A': '52-53',
    '52B': '52-53',
    '53A': '52-53',
    '53B': '52-53',
    '531': '52-53',
    '532': '52-53',
    '533': '52-53',
    '541': '54',
    '561': '56',
    '562': '56',
    '620': '62',
    '621': '62',
    '623': '62',
    '624': '62',
    '710': '71',
    '713': '71',
    '71A': '71',
    '720': '72',
    '721': '72',
    '722': '72',
    '81A': '81',
    '811': '81',
    '812': '81',
    '813': '81',
    '814': '81'
}

# Define a NAICS aggregation grouping for 1997-2008
naics_agg_97_08 = {
    '11A0': '111-112',
    '1130': '113',
    '1140': '114',
    '1150': '115',
    '2111': '211',
    '2121': '212',
    '2122': '212',
    '2123': '212',
    '2131': '213',
    '2211': '221',
    '221A': '221',
    '230A': '23',
    '230X': '23',
    '230H': '23',
    '230I': '23',
    '3111': '311',
    '3113': '311',
    '3114': '311',
    '3115': '311',
    '3116': '311',
    '3117': '311',
    '311A': '311',
    '312A': '312',
    '312B': '312',
    '312C': '312',
    '312D': '312',
    '3122': '312',
    '31A0': '313-314',
    '3150': '315-316',
    '3160': '315-316',
    '3210': '321',
    '3221': '322',
    '3222': '322',
    '3231': '323',
    '3241': '324',
    '3251': '325',
    '3252': '325',
    '3253': '325',
    '3254': '325',
    '325A': '325',
    '3261': '326',
    '3262': '326',
    '3273': '327',
    '327A': '327',
    '3310': '331',
    '3320': '332',
    '3330': '333',
    '3341': '334',
    '334A': '334',
    '3352': '335',
    '335A': '335',
    '3361': '336',
    '3362': '336',
    '3363': '336',
    '3364': '336',
    '3365': '336',
    '3366': '336',
    '3369': '336',
    '3370': '337',
    '3390': '339',
    '4100': '41',
    '4A00': '44-45',
    '4810': '48-49',
    '4820': '48-49',
    '4830': '48-49',
    '4840': '48-49',
    '4850': '48-49',
    '4860': '48-49',
    '48B0': '48-49',
    '49A0': '48-49',
    '4930': '48-49',
    '5120': '51',
    '5131': '51',
    '513A': '51',
    '51A0': '51',
    '51B0': '51',
    '5A01': '52-53',
    '5A02': '52-53',
    '5A03': '52-53',
    '5A04': '52-53',
    '5A05': '52-53',
    '5A06': '52-53',
    '5418': '54',
    '541A': '54',
    '541B': '54',
    '5610': '56',
    '5620': '56',
    '62A0': '62',
    '7100': '71',
    '7200': '72',
    '8110': '81',
    '813A': '81',
    '81A0': '81'
}

# Define a NAICS aggregation grouping for 1961-2008
naics_agg_61_08 = {
    'Accommodation and food services': '72',
    'Administrative and support services': '56',
    'Air, rail, water and scenic and sightseeing transportation and support activities for transportation': '48-49',
    'Arts, entertainment and recreation': '71',
    'Beverage and tobacco product manufacturing': '312',
    'Broadcasting and telecommunications': '51', 
    'Chemical manufacturing': '325',
    'Clothing manufacturing': '315-316',
    'Computer and electronic product manufacturing': '334', 
    'Construction': '23',
    'Crop and animal production': '111-112', 
    'Electric power generation, transmission and distribution': '221',
    'Electrical equipment, appliance and component manufacturing': '335',
    'Fabricated metal product manufacturing': '332',
    'Finance, insurance, real estate and rental and leasing': '52-53',
    'Fishing, hunting and trapping': '114', 
    'Food manufacturing': '311',
    'Forestry and logging': '113',
    'Furniture and related product manufacturing': '337',
    'Health care and social assistance': '62',
    'Leather and allied product manufacturing': '315-316',
    'Machinery manufacturing': '333', 
    'Mining (except oil and gas)': '212',
    'Miscellaneous manufacturing': '339',
    'Motion picture and sound recording industries': '51',
    'Natural gas distribution, water and other systems': '221',
    'Non-metallic mineral product manufacturing': '327',
    'Oil and gas extraction': '211',
    'Operating, office, cafeteria and laboratory supplies': 'FC1',
    'Paper manufacturing': '322',
    'Personal and laundry services and private households': '81',
    'Petroleum and coal products manufacturing': '324',
    'Pipeline transportation': '48-49',
    'Plastics and rubber products manufacturing': '326',
    'Postal service and couriers and messengers': '48-49',
    'Primary metal manufacturing': '331',
    'Printing and related support activities': '323',
    'Professional, scientific and technical services': '54',
    'Publishing industries, information services and data processing services': '51',
    'Publishing, broadcasting, telecommunications, and other information services': '51',
    'Repair and maintenance': '81', 
    'Retail trade': '44-45',
    'Support activities for agriculture and forestry': '115',
    'Support activities for mining and oil and gas extraction': '213',
    'Textile and textile product mills': '313-314', 
    'Transit and ground passenger transportation': '48-49',
    'Transportation equipment manufacturing': '336', 
    'Transportation margins': 'FC2',
    'Travel, entertainment, advertising and promotion': 'FC3',
    'Truck transportation': '48-49', 
    'Warehousing and storage': '48-49',
    'Waste management and remediation services': '56', 
    'Wholesale trade': '41',
    'Wood product manufacturing': '321'
}

########################################################################
# Prepare the Table 36-10-0217-01 Statistics Canada data               # 
########################################################################

# Retrieve the data from Table 36-10-0217-01
df_cl = sc.table_to_df('36-10-0217-01')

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
df_cl = df_cl[~df_cl['North American Industry Classification System (NAICS)'].isin(drop_list)]

# Keep the relevant variables
df_cl = df_cl[df_cl['Multifactor productivity and related variables'].isin(['Gross output', 'Gross domestic product (GDP)', 'Capital cost', 'Labour compensation',])]

# Reshape the DataFrame
df_cl = df_cl.pivot_table(index=['North American Industry Classification System (NAICS)', 'REF_DATE'], 
                          columns='Multifactor productivity and related variables', 
                          values='VALUE').reset_index().rename_axis(None, axis=1)

# Rename the columns
df_cl = df_cl.rename(columns={
    'North American Industry Classification System (NAICS)': 'industry',
    'REF_DATE': 'date',
    'Gross output': 'sales',
    'Gross domestic product (GDP)': 'va', 
    'Capital cost': 'capital_cost',
    'Labour compensation': 'labor_cost'
})

# Recode the date column to year
df_cl['year'] = df_cl['date'].dt.year
df_cl = df_cl.drop(columns=['date'])
df_cl = df_cl[df_cl['year'] < 2020]

# Map the industry name to the NAICS code
df_cl['naics'] = df_cl['industry'].map(industry_to_naics)

# The common boundaries used in the paper. The output keeps one row per
# industry-year and adds factor weights for the two restricted boundaries.
SCOPES = {'': set(), '_no_oge': {'211'}, '_no_stagnant': {'211', '212', '52-53'}}
FACTORS = ['capital', 'labor']
industries = sorted(df_cl['naics'].unique())
if len(industries) != 39 or df_cl.duplicated(['year', 'naics']).any():
    raise ValueError('Invalid industry-year keys in the productivity table')


def book_flows(year):
    """Read domestic intermediate flows and gross output from the same sheet."""
    if year <= 2008:
        name = f'IOTs national symmetric domestic and imports L-Public {year}.xls'
        header, first_row, last_row = 13, 15, 107
        codes = naics_agg_97_08
    else:
        name = ('IOTs national symmetric domestic and imports L61 2009.xls' if year == 2009
                else f'IOTs national symmetric domestic and imports L97 {year}.xlsx')
        header, first_row, last_row = 10, 12, None
        codes = naics_agg

    source = pd.read_excel(DATA_DIR / name, sheet_name='Domestic', header=None)

    def industry_code(value):
        if not isinstance(value, str):
            return None
        if year <= 2008:
            return codes.get(value)
        if value.startswith('BS') and value not in {'BS551113', 'BS610000', 'BS61000'}:
            short = value[2:5]
            return codes.get(short, short)
        return None

    supplier_codes = source.iloc[first_row:last_row, 1].map(industry_code)
    buyer_codes = source.iloc[header].map(industry_code)
    selected = supplier_codes.isin(industries)
    purchasers = buyer_codes.isin(industries)
    raw = source.iloc[first_row:last_row].loc[selected, purchasers].apply(pd.to_numeric, errors='coerce')
    raw.index = supplier_codes.loc[selected]
    raw.columns = buyer_codes.loc[purchasers]
    flows = raw.groupby(level=0).sum().T.groupby(level=0).sum().T
    gross = pd.to_numeric(source.iloc[first_row:last_row, -2].loc[selected], errors='raise').rename('output')
    gross.index = pd.Index(supplier_codes.loc[selected].to_numpy(), name='supplier')
    return flows, gross.groupby(level=0).sum()


# Recent symmetric input-output tables are at basic prices. International
# imports enter total uses with a negative sign. Allocate domestic supply
# proportionally across destinations within each harmonized supplying group.
recent = sc.table_to_df('36-10-0001-01').query("Valuation == 'Basic price'").copy()
recent['year'] = recent['REF_DATE'].dt.year
recent = recent[recent['year'].between(2013, 2019)]
recent['supplier'] = recent['Supply'].str.extract(r'\[(BS\w+)\]')[0]
recent = recent[~recent['supplier'].isin(['BS551113', 'BS610000'])].copy()
recent['supplier'] = recent['supplier'].str[2:5].replace(naics_agg)
buyer = recent['Use'].str.extract(r'\[(BS\w+)\]')[0]
recent['buyer'] = buyer.where(~buyer.isin(['BS551113', 'BS610000'])).str[2:5].replace(naics_agg)


def recent_flows(year):
    table = recent[recent['year'] == year]
    flows = table.pivot_table(index='supplier', columns='buyer', values='VALUE', aggfunc='sum')
    output = table.loc[table['Use'] == 'Total use'].groupby('supplier')['VALUE'].sum()
    imports = -table.loc[table['Use'].str.contains(r'\[INTIM')].groupby('supplier')['VALUE'].sum()
    domestic = output / (output + imports.reindex(output.index, fill_value=0))
    return flows.mul(domestic, axis=0), output


# Retrieve the data from Table 36-10-0407-01
df = sc.table_to_df('36-10-0407-01')

# Keep the relevant columns
df = df[['REF_DATE', 'Inputs-outputs', 'North American Industry Classification System (NAICS)', 'Commodity', 'VALUE']].rename(columns={'REF_DATE': 'date', 'Inputs-outputs': 'io', 'North American Industry Classification System (NAICS)': 'naics', 'Commodity': 'commodity', 'VALUE': 'value'})

# Recode the date column to year
df['year'] = df['date'].dt.year
df = df.drop(columns=['date'])
df = df[df['year'] < 2020]

# Create an input and an output DataFrame
df_i = df[df['io'] == 'Inputs'].drop(columns=['io'])
df_o = df[df['io'] == 'Outputs'].drop(columns=['io'])

# Use total domestic commodity output to allocate imports and domestic supply.
commodity_output = df_o[df_o['naics'] == 'Total industries'].pivot(
    index='commodity', columns='year', values='value')

# Map the aggregation grouping
df_i = df_i[df_i['naics'].isin(naics_agg_61_08.keys())]
df_i['naics'] = df_i['naics'].map(naics_agg_61_08)
df_o = df_o[df_o['naics'].isin(naics_agg_61_08.keys())]
df_o['naics'] = df_o['naics'].map(naics_agg_61_08)

# Drop the "Total commodities" rows
df_i = df_i[df_i['commodity'] != 'Total commodities']
df_o = df_o[df_o['commodity'] != 'Total commodities']

# Recode "Transportation margins" as "Other transportation and storage"
df_i = df_i[df_i['naics'] != 'FC2']
df_i.loc[df_i['commodity'] == 'Transportation margins', 'commodity'] = 'Other transportation and storage'
df_i = df_i.groupby(['year', 'naics', 'commodity'], as_index=False).aggregate({'value': 'sum'})
df_o = df_o[df_o['naics'] != 'FC2']

# Reallocate the intermediate inputs of the first fictive industry to actual industries
fc1_output = df_o.loc[df_o['naics'] == 'FC1', 'commodity'].unique()[0]
df_o = df_o[df_o['naics'] != 'FC1']
df_i_fc1 = df_i[df_i['naics'] == 'FC1']
df_i = df_i[df_i['naics'] != 'FC1']
df_i_fc1['share'] = df_i_fc1.groupby('year', as_index=False)['value'].transform(lambda x: x / x.sum())
df_i = pd.merge(df_i.loc[df_i['commodity'] != fc1_output, :], df_i.loc[df_i['commodity'] == fc1_output, ['year', 'naics', 'value']].rename(columns={'value': 'value_fc1'}), how='left', on=['year', 'naics'])
df_i['value_fc1'] = df_i['value_fc1'].fillna(0)
df_i = pd.merge(df_i, df_i_fc1[['year', 'commodity', 'share']], how='left', on=['year', 'commodity'])
df_i['share'] = df_i['share'].fillna(0)
df_i['value'] = df_i['value'] + df_i['value_fc1'] * df_i['share']
df_i = df_i.drop(columns=['value_fc1', 'share'])

# Reallocate the intermediate inputs of the third fictive industry to actual industries
fc3_output = df_o.loc[df_o['naics'] == 'FC3', 'commodity'].unique()[0]
df_o = df_o[df_o['naics'] != 'FC3']
df_i_fc3 = df_i[df_i['naics'] == 'FC3']
df_i = df_i[df_i['naics'] != 'FC3']
df_i_fc3['share'] = df_i_fc3.groupby('year', as_index=False)['value'].transform(lambda x: x / x.sum())
df_i = pd.merge(df_i.loc[df_i['commodity'] != fc3_output, :], df_i.loc[df_i['commodity'] == fc3_output, ['year', 'naics', 'value']].rename(columns={'value': 'value_fc3'}), how='left', on=['year', 'naics'])
df_i['value_fc3'] = df_i['value_fc3'].fillna(0)
df_i = pd.merge(df_i, df_i_fc3[['year', 'commodity', 'share']], how='left', on=['year', 'commodity'])
df_i['share'] = df_i['share'].fillna(0)
df_i['value'] = df_i['value'] + df_i['value_fc3'] * df_i['share']
df_i = df_i.drop(columns=['value_fc3', 'share'])


# Early tables report commodity uses rather than domestic purchases by
# supplying industry. Convert each use at the industry's domestic share of
# commodity supply, using the recorded import values from table 36-10-0404-01.
archive = DATA_DIR / '36100404-eng.zip'
with TemporaryDirectory() as download:
    imports_path = archive
    if not archive.exists():
        imports_path = Path(download) / archive.name
        urlretrieve(f'https://www150.statcan.gc.ca/n1/tbl/csv/{archive.name}', imports_path)
    with ZipFile(imports_path) as source:
        imports = pd.read_csv(source.open('36100404.csv'), low_memory=False)
imports = -imports.loc[imports['Final demand categories'] == 'Imports, international'].pivot(
    index='Commodity', columns='REF_DATE', values='VALUE')


def historical_flows(year):
    use = df_i.loc[df_i['year'] == year].pivot_table(
        index='commodity', columns='naics', values='value', aggfunc='sum')
    make = df_o.loc[df_o['year'] == year].pivot_table(
        index='commodity', columns='naics', values='value', aggfunc='sum').fillna(0)
    use = use.reindex(make.index, fill_value=0).fillna(0)
    domestic = commodity_output[year].reindex(make.index).fillna(0)
    imports_year = imports[year].reindex(make.index).fillna(0)
    total_supply = (domestic + imports_year).clip(lower=0)
    # The source tables are rounded and the fictive-industry concordance
    # changes some uses. Balance any excess use against available supply
    # before allocating it, so the implied domestic final sales stay feasible.
    gross_output = make.sum(axis=0)
    capacity = pd.concat([total_supply, use.sum(axis=1), make.sum(axis=1)], axis=1).max(axis=1)
    supplier_share = make.div(capacity.replace(0, np.nan), axis=0).fillna(0)
    return supplier_share.T @ use, gross_output


def network_weights(transactions, gross_output, factor_cost, selected):
    """Solve cost-based Domar weights for the specified industry boundary."""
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


observations = []
for year in range(1961, 2020):
    if year < 1997:
        transactions, output = historical_flows(year)
    elif year < 2013:
        transactions, output = book_flows(year)
    else:
        transactions, output = recent_flows(year)

    missing = set(industries) - set(transactions.index)
    if missing != ({'115'} if year <= 1980 else set()):
        raise ValueError(f'{year}: unexpected missing suppliers {sorted(missing)}')
    if set(transactions.columns) != set(transactions.index) or set(output.index) != set(transactions.index):
        raise ValueError(f'{year}: supplier and purchaser coverage differ')
    transactions = transactions.reindex(index=industries, columns=industries, fill_value=0).fillna(0)
    output = output.reindex(industries, fill_value=0)
    factor_cost = df_cl[df_cl['year'] == year].set_index('naics')[['capital_cost', 'labor_cost']]
    factor_cost.columns = FACTORS
    if year >= 1997:
        factor_cost = factor_cost * 1000  # IO and KLEMS are in thousands and millions, respectively.
    if factor_cost.reindex(industries).isna().any().any():
        raise ValueError(f'{year}: missing primary-factor costs')

    annual = pd.DataFrame({'year': year}, index=pd.Index(industries, name='naics'))
    for suffix, excluded in SCOPES.items():
        selected = [industry for industry in industries if industry not in excluded]
        weights = network_weights(transactions, output, factor_cost, selected)
        if not suffix:
            annual['lambda'] = weights.loc[selected]
        annual[f'lambda_k{suffix}'] = weights['capital']
        annual[f'lambda_l{suffix}'] = weights['labor']
    observations.append(annual.reset_index())

df_lambda = pd.concat(observations, ignore_index=True).sort_values(['naics', 'year'])
weight_columns = [name for name in df_lambda if name.startswith('lambda')]
df_lambda[weight_columns] = df_lambda.groupby('naics')[weight_columns].transform(
    lambda values: values.rolling(2).mean())

# Write atomically beside the actual file so a failed build preserves the
# preceding weights and the repository's Dropbox symlink stays intact.
destination = args.output.resolve()
with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=destination.parent,
                        prefix='.lambda-', delete=False) as stream:
    temporary = Path(stream.name)
    try:
        df_lambda.sort_values(['year', 'naics']).to_csv(stream, index=False)
        stream.close()
        temporary.chmod(destination.stat().st_mode & 0o777 if destination.exists() else 0o644)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
print(f'Wrote {len(df_lambda)} industry-year weights to {args.output}')
