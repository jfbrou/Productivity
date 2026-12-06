"""
Standalone script for the CPP report on Canada's labor productivity growth.

This script implements a three-term decomposition of aggregate labor
productivity growth using industry-level data from Statistics Canada
(Table 36-10-0217-01), covering 39 NAICS industries over 1961-2019.

For the international comparison, the script uses Penn World Table 11.0
for OECD countries.

METHODOLOGY
-----------
Domestic labor productivity is observed real value added per hour.
The decomposition separates fixed-share industry TFP, changes in industry
shares, capital per hour, labor composition, and a reconciliation term
between observed output and the industry growth-accounting inputs.

The script also computes a simple international comparison using
Penn World Table 11.0 for OECD countries.

DATA SOURCES
------------
1. Statistics Canada Table 36-10-0217-01 (Canadian industry-level data)
2. Penn World Table 11.0 (international comparison)

OUTPUTS
-------
- figures/note_labor_productivity.png   (Figure 1: LP slowdown bridge, 1980-2000 to 2000-2019)
- figures/note_tfp_decomposition.png    (Figure 2: TFP with/without Baumol)
- figures/note_hulten_contributors.png  (Figure 3: Industry LP contributors)
- figures/note_baumol_scatter.png       (Figure 4: VA share vs TFP growth)
- figures/note_tfp_slowdown.png         (Figure 5: Industry TFP slowdown)
- tables/note_decomposition.tex         (Table 1: Canadian decomposition)
- tables/note_decomposition_kl.tex      (Diagnostic: K/L version of the decomposition)
- figures/note_oecd_rankings.png        (Figure 5: Original OECD LP rank change)
- tables/note_lp_levels.tex             (Table 2: Original OECD LP levels in 2019)
- tables/note_international.tex         (Table 3: Original OECD LP growth decomposition, 2000-2019)

Author: Jean-Felix Brouillette (HEC Montreal)
"""

import re
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rc
from stats_can import StatsCan

########################################################################
# Helper functions                                                      #
########################################################################

def setup_figure():
    """Create a figure with the project's standard formatting."""
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return fig, ax


def finalize_figure(fig, ax, filepath, source='Statistique Canada', bbox_inches='tight'):
    """Add source attribution, save to disk, and close."""
    if ax is None:
        fig.text(0.99, 0.995, f'Source : {source}', fontsize=8,
                 color='k', ha='right', va='top')
        fig.tight_layout(rect=[0, 0, 1, 0.985])
    else:
        ax.text(1, 1.01, f'Source : {source}', fontsize=8,
                color='k', ha='right', va='bottom', transform=ax.transAxes)
        fig.tight_layout()
    fig.savefig(filepath, transparent=True, dpi=300, bbox_inches=bbox_inches)
    plt.close()


def format_fr_number(value, digits=2):
    """Format a number with French decimal commas."""
    rounded_zero = 0.5 * 10 ** (-digits)
    if abs(value) < rounded_zero:
        value = 0.0
    return f'{value:.{digits}f}'.replace('.', ',')


def format_fr_rank(value):
    """Format an integer rank in French."""
    return f'{int(value)}e'


def latex_escape(text):
    """Escape the subset of LaTeX special characters used in labels."""
    return text.replace('&', r'\&')


def annualize(series_or_df, col, start, end):
    """Compute annualized growth rate (%) over a subperiod.

    Sums the column for years (start, end] and divides by the number
    of years. The start year itself is excluded because growth rates
    are defined as t vs t-1, so the first year of growth in a subperiod
    starting at t0 is t0+1.
    """
    mask = (series_or_df['year'] > start) & (series_or_df['year'] <= end)
    return 100 * series_or_df.loc[mask, col].sum() / (end - start)


def annualize_decomp(decomp_df, col, start, end):
    """Annualize a column from a decomposition DataFrame.

    The decomposition DataFrames have a zero-row at the start year
    (since cumulative growth starts at zero). This row does not affect
    the sum, so we sum all rows and divide by the number of years.
    """
    return 100 * decomp_df[col].sum() / (end - start)


def compute_tfp_decomposition(df_ind, start, end, base_col):
    """Compute within/Baumol TFP decomposition for a subperiod.

    Parameters
    ----------
    df_ind : DataFrame
        Industry-level panel with columns 's_bar', 'tfp_growth', and base_col.
    start, end : int
        Start and end years of the subperiod.
    base_col : str
        Column name for the base-period VA shares (e.g., 's_1961').

    Returns
    -------
    DataFrame with columns: year, within, baumol, total.
        'within' = sum_i S_{i,t0} * d ln A_i  (base-period weights)
        'baumol' = sum_i (S_bar_i - S_{i,t0}) * d ln A_i  (weight changes)
        'total'  = within + baumol = current-share weighted industry TFP
    """
    result = pd.DataFrame({'year': range(start, end + 1)})

    d = df_ind.copy()
    d['within_term'] = d[base_col] * d['tfp_growth']
    d['baumol_term'] = (d['s_bar'] - d[base_col]) * d['tfp_growth']

    agg_terms = d.groupby('year').agg(
        within=('within_term', 'sum'),
        baumol=('baumol_term', 'sum')
    ).reset_index()

    result = pd.merge(result, agg_terms, on='year', how='left')
    # Set start year to zero: this is the baseline for cumulative sums.
    # Growth in year t is measured from t-1 to t, so the first actual
    # growth observation for a subperiod starting at t0 is at t0+1.
    result.loc[result['year'] == start, ['within', 'baumol']] = 0.0
    result['total'] = result['within'] + result['baumol']

    return result


def industry_lp_contrib(df_ind, yearly_df, start, end):
    """Allocate growth of measured value added per hour to industries."""
    cols = ['year', 'industry', 's_bar', 'va_growth', 'hours_change']
    interval = df_ind.loc[df_ind['year'].between(start + 1, end), cols].copy()
    interval = interval.merge(yearly_df[['year', 'log_mean_hours']], on='year', validate='many_to_one')
    interval['total_lp'] = (interval['s_bar'] * interval['va_growth']
                            - interval['hours_change'] / interval['log_mean_hours'])
    return 100 * interval.groupby('industry')[['total_lp']].sum() / (end - start)


def industry_tfp_contrib(df_ind, start, end, base_col):
    """Annualized industry contributions to aggregate TFP growth.

    Returns the fixed-share and changing-share industry MFP contributions,
    annualized over the requested subperiod.
    """
    cols = ['year', 'industry', 's_bar', base_col, 'tfp_growth']
    active = df_ind.loc[(df_ind['year'] > start) & (df_ind['year'] <= end), cols].copy()

    active['within_term'] = active[base_col] * active['tfp_growth']
    active['baumol_term'] = (active['s_bar'] - active[base_col]) * active['tfp_growth']

    contrib = (
        100
        * active.groupby('industry')[['within_term', 'baumol_term']].sum()
        / (end - start)
    )
    contrib = contrib.rename(columns={
        'within_term': 'within_tfp',
        'baumol_term': 'baumol_tfp',
    })
    contrib['total_tfp'] = contrib['within_tfp'] + contrib['baumol_tfp']
    return contrib


def aggregate_to_nace(df):
    """Aggregate 39-industry panel to 15 NACE sectors via T\"ornqvist indices.

    Used only for the international comparison (Table 2), where Canadian
    data must match the international NACE-style aggregation used in the project.

    Dollar variables (va, capital_cost, labor_cost) are summed.
    Growth rates are T\"ornqvist-aggregated using within-sector weights:
      d ln A_N = Σ_{i∈N} (s̄_i / s̄_N) * d ln A_i
      d ln K_N = Σ_{i∈N} (ω̄^K_i / ω̄^K_N) * d ln K_i
      d ln L_N = Σ_{i∈N} (ω̄^L_i / ω̄^L_N) * d ln L_i

    The nesting property ensures Σ_N s̄_N * d ln A_N = Σ_i s̄_i * d ln A_i.
    """
    df = df.copy()
    df['nace'] = df['naics'].map(NAICS_TO_NACE)

    # Sum dollar variables within each (nace, year) — all years incl. 1961
    dollars = df.groupby(['nace', 'year']).agg(
        va=('va', 'sum'),
        capital_cost=('capital_cost', 'sum'),
        labor_cost=('labor_cost', 'sum'),
    ).reset_index()

    # Within-sector sums of T\"ornqvist weights for growth rate aggregation
    df['s_bar_N'] = df.groupby(['nace', 'year'])['s_bar'].transform('sum')
    df['omk_N'] = df.groupby(['nace', 'year'])['omega_k_bar'].transform('sum')
    df['oml_N'] = df.groupby(['nace', 'year'])['omega_l_bar'].transform('sum')

    # Weighted growth rates
    df['tfp_w'] = (df['s_bar'] / df['s_bar_N']) * df['tfp_growth']
    df['cap_w'] = (df['omega_k_bar'] / df['omk_N']) * df['capital_growth']
    df['lab_w'] = (df['omega_l_bar'] / df['oml_N']) * df['labor_growth']

    # Sum with min_count=1 so 1961 (all-NaN) stays NaN instead of 0
    growth = (df.groupby(['nace', 'year'])[['tfp_w', 'cap_w', 'lab_w']]
              .sum(min_count=1).reset_index())
    growth = growth.rename(columns={
        'tfp_w': 'tfp_growth', 'cap_w': 'capital_growth', 'lab_w': 'labor_growth'})

    result = pd.merge(dollars, growth, on=['nace', 'year'])

    # Recompute VA shares
    result['va_agg'] = result.groupby('year')['va'].transform('sum')
    result['s'] = result['va'] / result['va_agg']
    result['s_bar'] = result.groupby('nace')['s'].transform(
        lambda x: x.rolling(2).mean())

    # Recompute capital cost shares
    result['capital_cost_agg'] = result.groupby('year')['capital_cost'].transform('sum')
    result['omega_k'] = result['capital_cost'] / result['capital_cost_agg']
    result['omega_k_bar'] = result.groupby('nace')['omega_k'].transform(
        lambda x: x.rolling(2).mean())

    # Recompute labor cost shares
    result['labor_cost_agg'] = result.groupby('year')['labor_cost'].transform('sum')
    result['omega_l'] = result['labor_cost'] / result['labor_cost_agg']
    result['omega_l_bar'] = result.groupby('nace')['omega_l'].transform(
        lambda x: x.rolling(2).mean())

    # Base-period VA shares for subperiod decompositions
    for base_year, label in [(1962, 's_1961'), (1980, 's_1980'), (2000, 's_2000')]:
        base = result.loc[result['year'] == base_year,
                          ['nace', 's_bar']].rename(columns={'s_bar': label})
        result = pd.merge(result, base, on='nace', how='left')

    # Rename nace→naics for downstream compatibility
    result = result.rename(columns={'nace': 'naics'})
    result = result.sort_values(['naics', 'year']).reset_index(drop=True)

    return result


########################################################################
# Configuration                                                         #
########################################################################

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / 'data'
FIG_DIR = ROOT_DIR / 'figures'
TAB_DIR = ROOT_DIR / 'tables'

sc = StatsCan(data_folder=DATA_DIR)

rc('font', **{'family': 'sans-serif', 'sans-serif': ['Fira Sans']})
rc('text', usetex=True)
rc('text.latex', preamble=r'\usepackage[sfdefault,light]{FiraSans}'
                          r'\usepackage[T1]{fontenc}'
                          r'\usepackage[utf8]{inputenc}')

PALETTE = ['#002855', '#26d07c', '#ff585d', '#f3d03e',
           '#0072ce', '#eb6fbd', '#00aec7', '#888b8d']

########################################################################
# Constants: industry classification and variable selection             #
########################################################################

# Maps StatsCan industry names to short NAICS codes (39 industries).
# These are the leaf-level industries in Table 36-10-0217-01 after
# dropping aggregate sectors and sub-industries listed in DROP_LIST.
INDUSTRY_TO_NAICS = {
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

# NAICS → NACE concordance for aggregation to 15 sectors (used for Table 2).
# O (Public admin) and P (Education) are absent from Canadian business-sector data.
NAICS_TO_NACE = {
    '111-112': 'A', '113': 'A', '114': 'A', '115': 'A',
    '211': 'B', '212': 'B', '213': 'B',
    '311': 'C', '312': 'C', '313-314': 'C', '315-316': 'C',
    '321': 'C', '322': 'C', '323': 'C', '324': 'C', '325': 'C',
    '326': 'C', '327': 'C', '331': 'C', '332': 'C', '333': 'C',
    '334': 'C', '335': 'C', '336': 'C', '337': 'C', '339': 'C',
    '221': 'D-E',
    '23': 'F',
    '41': 'G', '44-45': 'G',
    '48-49': 'H',
    '72': 'I',
    '51': 'J',
    '52-53': 'K-L',
    '54': 'M',
    '56': 'N',
    '62': 'Q',
    '71': 'R',
    '81': 'S',
}

INDUSTRY_TO_NACE = {
    industry: NAICS_TO_NACE[naics]
    for industry, naics in INDUSTRY_TO_NAICS.items()
}

NACE_ABBREV = {
    'A': r'Agriculture, foresterie et p\^eche',
    'B': r'Mines, p\'etrole et gaz',
    'C': 'Fabrication',
    'D-E': r'Services publics',
    'F': 'Construction',
    'G': 'Commerce',
    'H': r'Transport et entreposage',
    'I': r'H\'ebergement et restauration',
    'J': r'Information et culture',
    'K-L': r'Finance, assurance et immobilier',
    'M': r'Services prof., sci. et tech.',
    'N': r'Soutien, d\'echets et assainissement',
    'Q': r'Sant\'e et assistance sociale',
    'R': r'Arts, spectacles et loisirs',
    'S': r'Autres services',
}

STATSCAN_SECTOR_FR = {
    'Accommodation and food services [72]': r'Services d\'h\'ebergement et de restauration',
    'Administrative and support, waste management and remediation services [56]': (
        r'Services administratifs, de soutien, de gestion des d\'echets et d\'assainissement'
    ),
    'Arts, entertainment and recreation [71]': r'Arts, spectacles et loisirs',
    'Beverage and tobacco product manufacturing [312]': 'Fabrication',
    'Chemical manufacturing [325]': 'Fabrication',
    'Clothing, Leather and allied product manufacturing': 'Fabrication',
    'Computer and electronic product manufacturing [334]': 'Fabrication',
    'Construction [23]': 'Construction',
    'Crop and animal production': r'Agriculture, foresterie, p\^eche et chasse',
    'Electrical equipment, appliance and component manufacturing [335]': 'Fabrication',
    'Fabricated metal product manufacturing [332]': 'Fabrication',
    'Finance, insurance, real estate and renting and leasing': (
        r'Finance, assurances, services immobiliers et de location'
    ),
    'Fishing, hunting and trapping [114]': r'Agriculture, foresterie, p\^eche et chasse',
    'Food manufacturing [311]': 'Fabrication',
    'Forestry and logging [113]': r'Agriculture, foresterie, p\^eche et chasse',
    'Furniture and related product manufacturing [337]': 'Fabrication',
    'Health care and social assistance (except hospitals)': (
        r'Soins de sant\'e (sauf les h\^opitaux) et assistance sociale'
    ),
    'Information and cultural industries [51]': r'Industrie de l\'information et industrie culturelle',
    'Machinery manufacturing [333]': 'Fabrication',
    'Mining (except oil and gas) [212]': (
        r'Extraction mini\`ere, exploitation en carri\`ere, et extraction de p\'etrole et de gaz'
    ),
    'Miscellaneous manufacturing [339]': 'Fabrication',
    'Non-metallic mineral product manufacturing [327]': 'Fabrication',
    'Oil and gas extraction [211]': (
        r'Extraction mini\`ere, exploitation en carri\`ere, et extraction de p\'etrole et de gaz'
    ),
    'Other services (except public administration) [81]': (
        r'Autres services (sauf les administrations publiques)'
    ),
    'Paper manufacturing [322]': 'Fabrication',
    'Petroleum and coal products manufacturing [324]': 'Fabrication',
    'Plastics and rubber products manufacturing [326]': 'Fabrication',
    'Primary metal manufacturing [331]': 'Fabrication',
    'Printing and related support activities [323]': 'Fabrication',
    'Professional, scientific and technical services [54]': (
        r'Services professionnels, scientifiques et techniques'
    ),
    'Retail trade [44-45]': r'Commerce de d\'etail',
    'Support activities for agriculture and forestry [115]': (
        r'Agriculture, foresterie, p\^eche et chasse'
    ),
    'Support activities for mining and oil and gas extraction [213]': (
        r'Extraction mini\`ere, exploitation en carri\`ere, et extraction de p\'etrole et de gaz'
    ),
    'Textile and textile product mills': 'Fabrication',
    'Transportation and warehousing [48-49]': r'Transport et entreposage',
    'Transportation equipment manufacturing [336]': 'Fabrication',
    'Utilities [221]': r'Services publics',
    'Wholesale trade [41]': r'Commerce de gros',
    'Wood product manufacturing [321]': 'Fabrication',
}

STATSCAN_SECTOR_DISPLAY_FR = {
    r'Agriculture, foresterie, p\^eche et chasse': (
        r'Agriculture, foresterie,' '\n' r'p\^eche et chasse'
    ),
    r'Extraction mini\`ere, exploitation en carri\`ere, et extraction de p\'etrole et de gaz': (
        r'Extraction mini\`ere,' '\n' r'carri\`eres, p\'etrole et gaz'
    ),
    r'Services administratifs, de soutien, de gestion des d\'echets et d\'assainissement': (
        r'Services administratifs,' '\n' r'soutien, d\'echets' '\n' r'et assainissement'
    ),
    r'Industrie de l\'information et industrie culturelle': (
        r'Information et' '\n' r'industrie culturelle'
    ),
    r'Finance, assurances, services immobiliers et de location': (
        r'Finance, assurances,' '\n' r'immobilier et location'
    ),
    r'Services professionnels, scientifiques et techniques': (
        r'Services prof., sci.' '\n' r'et techniques'
    ),
    r'Soins de sant\'e (sauf les h\^opitaux) et assistance sociale': (
        r'Soins de sant\'e' '\n' r'(sauf h\^opitaux) et' '\n' r'assistance sociale'
    ),
    r'Services d\'h\'ebergement et de restauration': (
        r'H\'ebergement et' '\n' r'restauration'
    ),
    r'Autres services (sauf les administrations publiques)': (
        r'Autres services' '\n' r'(sauf admin. publiques)'
    ),
}

# Sectors to drop: aggregate industries and sub-industries that overlap
# with the 39 leaf-level industries above.
DROP_LIST = [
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

# Variables to keep from Table 36-10-0217-01.
RELEVANT_VARS = [
    'Multifactor productivity based on value-added',  # TFP index
    'Labour input',                                    # Labor input index
    'Capital input',                                   # Capital input index
    'Gross domestic product (GDP)',                     # Nominal VA ($)
    'Real gross domestic product (GDP)',                # Real VA index
    'Hours worked',                                    # Hours, in millions
    'Labour compensation',                             # Nominal labor cost ($)
    'Capital cost'                                     # Nominal capital cost ($)
]

INDUSTRY_ABBREV = {
    'Accommodation and food services': r'H\'ebergement et restauration',
    'Administrative and support, waste management and remediation services': r'Soutien, d\'echets et assainissement',
    'Arts, entertainment and recreation': r'Arts, spectacles et loisirs',
    'Beverage and tobacco product manufacturing': r'Boissons et tabac',
    'Chemical manufacturing': r'Produits chimiques',
    'Clothing, Leather and allied product manufacturing': r'V\^etements et cuir',
    'Computer and electronic product manufacturing': r'Informatique et \'electronique',
    'Construction': 'Construction',
    'Crop and animal production': r'Cultures et \'elevage',
    'Electrical equipment, appliance and component manufacturing': r'Mat\'eriel \'electrique',
    'Fabricated metal product manufacturing': r'Produits m\'etalliques',
    'Finance, insurance, real estate and renting and leasing': r'Finance, assurance et immobilier',
    'Fishing, hunting and trapping': r'P\^eche, chasse et pi\'egeage',
    'Food manufacturing': 'Aliments',
    'Forestry and logging': r'Foresterie et exploitation',
    'Furniture and related product manufacturing': r'Meubles et produits connexes',
    'Health care and social assistance (except hospitals)': r'Sant\'e et assistance sociale',
    'Information and cultural industries': r'Information et culture',
    'Machinery manufacturing': 'Machines',
    'Mining (except oil and gas)': r'Mines (hors p\'etrole et gaz)',
    'Miscellaneous manufacturing': r'Fabrication diverse',
    'Non-metallic mineral product manufacturing': r'Min\'eraux non m\'etalliques',
    'Oil and gas extraction': r'Extraction de p\'etrole et de gaz',
    'Other services (except public administration)': r'Autres services',
    'Paper manufacturing': 'Papier',
    'Petroleum and coal products manufacturing': r'P\'etrole et charbon',
    'Plastics and rubber products manufacturing': r'Plastique et caoutchouc',
    'Primary metal manufacturing': r'M\'etaux primaires',
    'Printing and related support activities': r'Impression et soutien',
    'Professional, scientific and technical services': r'Services prof., sci. et tech.',
    'Retail trade': r'Commerce de d\'etail',
    'Support activities for agriculture and forestry': r'Soutien agricole et forestier',
    'Support activities for mining and oil and gas extraction': r'Soutien minier et p\'etrolier',
    'Textile and textile product mills': 'Textiles',
    'Transportation and warehousing': r'Transport et entreposage',
    'Transportation equipment manufacturing': r'Mat\'eriel de transport',
    'Utilities': r'Services publics',
    'Wholesale trade': r'Commerce de gros',
    'Wood product manufacturing': r'Produits du bois',
}


def clean_industry_label(name):
    """Strip NAICS codes and shorten long industry labels for LaTeX figures."""
    base = re.sub(r'\s*\[.*?\]', '', name)
    return latex_escape(INDUSTRY_ABBREV.get(base, base))


def clean_nace_label(code):
    """Format a broad-sector NACE label for LaTeX figures."""
    return latex_escape(NACE_ABBREV.get(code, code))


def clean_statscan_sector_label(label):
    """Format a StatsCan broad-sector label for LaTeX figures."""
    return latex_escape(STATSCAN_SECTOR_DISPLAY_FR.get(label, label))

########################################################################
# 1. Fetch, clean, and validate the data                                #
########################################################################

print('Fetching data from Statistics Canada Table 36-10-0217-01...')
df = sc.table_to_df('36-10-0217-01')

# Filter to the 39 leaf-level industries
df = df[~df['North American Industry Classification System (NAICS)'].isin(DROP_LIST)]

# Keep the industry productivity and input measures
df = df[df['Multifactor productivity and related variables'].isin(RELEVANT_VARS)]

# Reshape from long to wide: one row per (industry, year)
df = df.pivot_table(
    index=['North American Industry Classification System (NAICS)', 'REF_DATE'],
    columns='Multifactor productivity and related variables',
    values='VALUE'
).reset_index().rename_axis(None, axis=1)

df = df.rename(columns={
    'North American Industry Classification System (NAICS)': 'industry',
    'REF_DATE': 'date',
    'Multifactor productivity based on value-added': 'tfp',
    'Labour input': 'labor',
    'Capital input': 'capital',
    'Gross domestic product (GDP)': 'va',
    'Real gross domestic product (GDP)': 'real_va',
    'Hours worked': 'hours',
    'Labour compensation': 'labor_cost',
    'Capital cost': 'capital_cost'
})

df['year'] = df['date'].dt.year
df = df.drop(columns=['date'])
df = df[df['year'] < 2020]
df['naics'] = df['industry'].map(INDUSTRY_TO_NAICS)
df = df.sort_values(['naics', 'year']).reset_index(drop=True)

# --- Data validation ---
n_industries = df['naics'].nunique()
n_years = df['year'].nunique()
assert n_industries == 39, f'Expected 39 industries, got {n_industries}'
assert df['year'].min() == 1961, f'Data starts at {df["year"].min()}, expected 1961'
assert df['year'].max() == 2019, f'Data ends at {df["year"].max()}, expected 2019'
assert len(df) == n_industries * n_years, (
    f'Unbalanced panel: {len(df)} rows for {n_industries}x{n_years}')
core = df[['tfp', 'capital', 'labor', 'va', 'labor_cost', 'capital_cost', 'real_va', 'hours']]
assert core.notna().all().all() and (core > 0).all().all(), (
    'Missing values in core variables')
print(f'Panel: {n_industries} industries x {n_years} years = {len(df)} observations')

########################################################################
# 2. Industry-level growth rates and Tornqvist weights                  #
########################################################################

# --- Growth rates (log-differences within each industry) ---
# d ln X_{it} = ln(X_{it}) - ln(X_{i,t-1})
# These are NaN for 1961 (no previous year) and defined for 1962-2019.
for var, col in [('tfp', 'tfp_growth'), ('capital', 'capital_growth'),
                 ('labor', 'labor_growth'), ('real_va', 'va_growth')]:
    df[col] = df.groupby('naics')[var].transform(lambda x: np.log(x).diff())

df['hours_change'] = df.groupby('naics')['hours'].diff()

# --- Nominal VA shares ---
# s_{it} = VA_{it} / sum_j VA_{jt}  (current-period share)
# s_bar_{it} = (s_{it} + s_{i,t-1}) / 2  (Tornqvist average)
df['va_agg'] = df.groupby('year')['va'].transform('sum')
df['s'] = df['va'] / df['va_agg']
df['s_bar'] = df.groupby('naics')['s'].transform(lambda x: x.rolling(2).mean())

# --- Capital cost shares (for Divisia capital aggregation) ---
# omega^K_{it} = capital_cost_{it} / sum_j capital_cost_{jt}
df['capital_cost_agg'] = df.groupby('year')['capital_cost'].transform('sum')
df['omega_k'] = df['capital_cost'] / df['capital_cost_agg']
df['omega_k_bar'] = df.groupby('naics')['omega_k'].transform(lambda x: x.rolling(2).mean())

# --- Labor cost shares (for Divisia labor aggregation) ---
# omega^L_{it} = labor_cost_{it} / sum_j labor_cost_{jt}
df['labor_cost_agg'] = df.groupby('year')['labor_cost'].transform('sum')
df['omega_l'] = df['labor_cost'] / df['labor_cost_agg']
df['omega_l_bar'] = df.groupby('naics')['omega_l'].transform(lambda x: x.rolling(2).mean())

# Hold the nominal value-added shares observed in the starting year fixed.
for base_year in (1961, 1980, 2000):
    base_shares = df.loc[df['year'] == base_year, ['naics', 's']].rename(columns={'s': f's_{base_year}'})
    df = pd.merge(df, base_shares, on='naics', how='left', validate='many_to_one')

# --- Validate Tornqvist weights ---
# Shares should sum to ~1 across industries for each year (1962+).
weight_sums = df[df['year'] >= 1962].groupby('year').agg(
    s_bar_sum=('s_bar', 'sum'),
    omega_k_sum=('omega_k_bar', 'sum'),
    omega_l_sum=('omega_l_bar', 'sum')
)
for col, label in [('s_bar_sum', 'VA shares'), ('omega_k_sum', 'Capital weights'),
                   ('omega_l_sum', 'Labor weights')]:
    deviation = (weight_sums[col] - 1).abs().max()
    print(f'{label} sum to 1 check — max deviation: {deviation:.6f}')
    assert deviation < 0.01, f'{label} do not sum to ~1'

# --- Cross-check: cumulative growth = log ratio of index levels ---
# For each industry, sum of d ln A_i from 1962-2019 should equal
# ln(TFP_{i,2019} / TFP_{i,1961}).
industry_check = df.groupby('naics').apply(
    lambda g: pd.Series({
        'cum_growth': g['tfp_growth'].sum(),
        'log_ratio': np.log(g['tfp'].iloc[-1] / g['tfp'].iloc[0])
    }),
    include_groups=False
)
max_disc = (industry_check['cum_growth'] - industry_check['log_ratio']).abs().max()
print(f'Industry TFP growth consistency — max discrepancy: {max_disc:.2e}')
assert max_disc < 1e-10, 'Industry-level growth rates inconsistent with index levels'

########################################################################
# 3. Step 1: Aggregate labor productivity decomposition                 #
########################################################################

# Measure output directly as chained industry real value added and use
# actual hours, an additive quantity. Keep labor services for composition.
agg = df.groupby('year').agg(capital_cost_total=('capital_cost', 'sum'),
                             labor_cost_total=('labor_cost', 'sum'),
                             hours=('hours', 'sum'))
agg['alpha_bar'] = (
    agg['capital_cost_total'] / (agg['capital_cost_total'] + agg['labor_cost_total'])
).rolling(2).mean()
agg['dlnH'] = np.log(agg['hours']).diff()
agg['log_mean_hours'] = (agg['hours'].diff() / agg['dlnH']).where(
    agg['dlnH'] != 0, agg['hours'])

df['dlnA_term'] = df['s_bar'] * df['tfp_growth']
df['dlnK_term'] = df['omega_k_bar'] * df['capital_growth']
df['dlnL_term'] = df['omega_l_bar'] * df['labor_growth']
df['dlnY_term'] = df['s_bar'] * df['va_growth']
yearly = df.groupby('year').agg(dlnA=('dlnA_term', 'sum'), dlnK=('dlnK_term', 'sum'),
                               dlnL=('dlnL_term', 'sum'), dlnY=('dlnY_term', 'sum'))
yearly = yearly.join(agg[['alpha_bar', 'dlnH', 'log_mean_hours']]).reset_index()
yearly['lp'] = yearly['dlnY'] - yearly['dlnH']
yearly['capital_per_hour'] = yearly['alpha_bar'] * (yearly['dlnK'] - yearly['dlnH'])
yearly['labor_composition'] = (1 - yearly['alpha_bar']) * (yearly['dlnL'] - yearly['dlnH'])
yearly['reconciliation'] = (yearly['dlnY'] - yearly['dlnA']
                            - yearly['alpha_bar'] * yearly['dlnK']
                            - (1 - yearly['alpha_bar']) * yearly['dlnL'])
yearly['tfp_cost'] = yearly['dlnA'] + yearly['reconciliation']
network_weights = pd.read_csv(DATA_DIR / 'lambda.csv', usecols=['year', 'lambda_k', 'lambda_l'])
yearly = yearly.merge(network_weights.drop_duplicates(), on='year', how='left', validate='one_to_one')
weights = yearly.loc[yearly['year'] > 1961, ['lambda_k', 'lambda_l']]
assert (weights > 0).all().all() and np.allclose(weights.sum(axis=1), 1)
yearly['tfp_network'] = yearly['dlnY'] - yearly['lambda_k'] * yearly['dlnK'] - yearly['lambda_l'] * yearly['dlnL']
yearly['capital_per_service'] = yearly['alpha_bar'] * (yearly['dlnK'] - yearly['dlnL'])
yearly['services_per_hour'] = yearly['dlnL'] - yearly['dlnH']

valid = yearly['year'] > 1961
assert np.allclose(yearly.loc[valid, 'lp'], yearly.loc[valid, [
    'dlnA', 'capital_per_hour', 'labor_composition', 'reconciliation'
]].sum(axis=1), atol=1e-12, rtol=0)
assert np.allclose(yearly.loc[valid, 'lp'], yearly.loc[valid, [
    'dlnA', 'capital_per_service', 'services_per_hour', 'reconciliation'
]].sum(axis=1), atol=1e-12, rtol=0)

PERIODS = [(1961, 2019), (1961, 1980), (1980, 2000), (2000, 2019)]
DECOMPS = [compute_tfp_decomposition(df, start, end, f's_{start}') for start, end in PERIODS]
decomp_full = DECOMPS[0]
within = [annualize_decomp(decomp, 'within', s, e) for decomp, (s, e) in zip(DECOMPS, PERIODS)]
baumol = [annualize_decomp(decomp, 'baumol', s, e) for decomp, (s, e) in zip(DECOMPS, PERIODS)]
lp = [annualize(yearly, 'lp', s, e) for s, e in PERIODS]
capital = [annualize(yearly, 'capital_per_hour', s, e) for s, e in PERIODS]
labor_composition = [annualize(yearly, 'labor_composition', s, e) for s, e in PERIODS]
recon = [annualize(yearly, 'reconciliation', s, e) for s, e in PERIODS]
kl_c = [annualize(yearly, 'capital_per_service', s, e) for s, e in PERIODS]
services_per_hour = [annualize(yearly, 'services_per_hour', s, e) for s, e in PERIODS]
for i, (start, end) in enumerate(PERIODS):
    active = DECOMPS[i].loc[lambda frame: frame['year'] > start].set_index('year')
    assert np.allclose(active['total'], yearly.set_index('year').loc[start + 1:end, 'dlnA'])
    assert np.isclose(lp[i], within[i] + baumol[i] + capital[i] + labor_composition[i] + recon[i])

lp_slowdown_mid_late = lp[2] - lp[3]
counterfactual_productivity_gap_2019 = 100 * np.expm1(lp_slowdown_mid_late * (2019 - 2000) / 100)

industry_lp_contrib_by_period = {}
for i, (start, end) in enumerate(PERIODS[1:], start=1):
    contrib = industry_lp_contrib(df, yearly, start, end).sort_values('total_lp')
    assert np.isclose(contrib['total_lp'].sum(), lp[i], atol=1e-10, rtol=0)
    industry_lp_contrib_by_period[f'{start}--{end}'] = contrib

print('Domestic decomposition (annual log percentage points)')
print(pd.DataFrame({
    'Output per hour': lp, 'Within': within, 'Baumol': baumol, 'Capital/hour': capital,
    'Labor composition': labor_composition, 'Reconciliation': recon, 'Capital/services': kl_c,
}, index=[f'{start}-{end}' for start, end in PERIODS]).to_string(float_format=lambda rate: f'{rate:.6f}'))


########################################################################
# 7. Figure 1: LP slowdown bridge (1980-2000 to 2000-2019)             #
########################################################################

fig, ax = setup_figure()

bridge_labels = [
    '1980--2000', 'PTF intra-\nsectorielle', 'Parts\nsectorielles', 'Capital',
    'Composition\ndu travail', r"\'Ecart" + "\n" + r"d'agr\'egation", '2000--2019',
]
x = np.arange(len(bridge_labels))
width = 0.72

start_level = lp[2]
steps = [values[3] - values[2] for values in (within, baumol, capital, labor_composition, recon)]
step_colors = [PALETTE[2] if step < 0 else PALETTE[1] for step in steps]
step_labels = [('+' if step > 0 else '') + format_fr_number(step, 2) for step in steps]

ax.bar(x[0], start_level, width, color=PALETTE[0], alpha=0.95)
ax.text(x[0], start_level + 0.05, format_fr_number(start_level, 2),
        ha='center', va='bottom', fontsize=11, fontweight='bold')

current_level = start_level
connector_levels = [start_level]
for idx, (step, color, label) in enumerate(zip(steps, step_colors, step_labels), start=1):
    bar_bottom = current_level if step >= 0 else current_level + step
    bar_height = abs(step)
    ax.bar(x[idx], bar_height, width, bottom=bar_bottom, color=color)
    if step >= 0:
        y_text = bar_bottom + bar_height + 0.04
        va = 'bottom'
    else:
        y_text = bar_bottom - 0.04
        va = 'top'
    ax.text(x[idx], y_text, label, ha='center', va=va, fontsize=10, fontweight='bold')
    current_level += step
    connector_levels.append(current_level)

ax.bar(x[-1], lp[3], width, color=PALETTE[0], alpha=0.98)
ax.text(x[-1], lp[3] + 0.05, format_fr_number(lp[3], 2),
        ha='center', va='bottom', fontsize=11, fontweight='bold')

for i in range(len(connector_levels)):
    ax.plot([x[i] + width / 2, x[i + 1] - width / 2],
            [connector_levels[i], connector_levels[i]],
            color='#4B5563', linewidth=0.9, linestyle=':')

ax.text(0.98, 0.88,
        f'Ralentissement total : {format_fr_number(lp_slowdown_mid_late, 2)} p.p.',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=10, color=PALETTE[0], fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(bridge_labels, fontsize=9)
ax.set_ylim(0, 2.10)
yticks = np.arange(0, 2.0 + 0.001, 0.5)
ax.set_yticks(yticks)
ax.set_yticklabels([format_fr_number(tick, 2) for tick in yticks], fontsize=11)
ax.set_ylabel(r'Croissance annualis\'ee (p.p.)', fontsize=11, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.02)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

finalize_figure(fig, ax, FIG_DIR / 'note_labor_productivity.png')

########################################################################
# 8. Figure 2: TFP decomposition (composition effect)                  #
########################################################################

fig, ax = setup_figure()

tfp_growth = yearly.set_index('year')['tfp_cost'].reindex(decomp_full['year'])
tfp_growth.loc[1961] = 0
assert tfp_growth.notna().all()
tfp_total_index = 100 * np.exp(tfp_growth.cumsum())
tfp_within_index = 100 * np.exp((tfp_growth - decomp_full.set_index('year')['baumol']).cumsum())

ax.plot(decomp_full['year'], tfp_total_index,
        label='Total', color=PALETTE[0], linewidth=2)
# Counterfactual: TFP if economic structure stayed at 1961 shares.
ax.plot(decomp_full['year'], tfp_within_index,
        label=r"Parts de 1961", color=PALETTE[1], linewidth=2)

ax.set_xlim(1961, 2019)
ax.set_xticks(range(1965, 2015 + 1, 5))
ax.set_xticklabels(range(1965, 2015 + 1, 5), fontsize=11)
ymin = 5 * np.floor((min(tfp_total_index.min(), tfp_within_index.min()) - 1) / 5)
ymax = 5 * np.ceil((max(tfp_total_index.max(), tfp_within_index.max()) + 1) / 5)
ystep = 10 if (ymax - ymin) > 60 else 5
yticks = np.arange(ymin, ymax + ystep, ystep)
ax.set_ylim(ymin, ymax)
ax.set_yticks(yticks)
ax.set_yticklabels([f'{int(t)}' for t in yticks], fontsize=11)
ax.set_ylabel(r"PTF agr\'eg\'ee (1961=100)", fontsize=11, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.02)
ax.grid(True, which='major', axis='y', color='gray', linestyle=':', linewidth=0.5)

green_x = 2007.5
green_y = np.interp(green_x, decomp_full['year'], tfp_within_index) + 2.4
blue_x = 2013.8
blue_y = np.interp(blue_x, decomp_full['year'], tfp_total_index) + 1.8
label_box = dict(facecolor='white', edgecolor='none', alpha=0.9, pad=0.2)

ax.text(green_x, green_y,
        r"Parts de 1961"
        + f' ({format_fr_number(tfp_within_index.iloc[-1], 0)})',
        color=PALETTE[1], fontsize=9.5, fontweight='bold', ha='left', va='center',
        bbox=label_box)
ax.text(blue_x, blue_y,
        f'Total ({format_fr_number(tfp_total_index.iloc[-1], 0)})',
        color=PALETTE[0], fontsize=9.5, fontweight='bold', ha='left', va='center',
        bbox=label_box)

finalize_figure(fig, ax, FIG_DIR / 'note_tfp_decomposition.png')

########################################################################
# 9. Figure 3: Industry LP contributors by subperiod                   #
########################################################################

fig, axes = plt.subplots(3, 1, figsize=(8.4, 11.4), sharex=True)
fig.patch.set_alpha(0.0)

panel_data = []
panel_bound = 0.0
for label, contrib in industry_lp_contrib_by_period.items():
    selected_idx = pd.Index(contrib['total_lp'].nsmallest(5).index)
    selected_idx = selected_idx.append(pd.Index(contrib['total_lp'].nlargest(5).index))
    selected = contrib.loc[selected_idx.unique()].sort_values('total_lp')
    panel_data.append((label, selected, contrib['total_lp'].sum()))
    panel_bound = max(panel_bound, selected['total_lp'].abs().max())

tick_step = 0.25 if panel_bound <= 1.5 else 0.5
x_bound = tick_step * np.ceil((panel_bound + 0.2) / tick_step)
xticks = np.arange(-x_bound, x_bound + 0.001, tick_step)
label_pad = max(0.04 * x_bound, 0.04)

for ax, (label, panel, total_lp_panel) in zip(axes, panel_data):
    ax.patch.set_alpha(0.0)
    y_pos = np.arange(len(panel))
    totals = panel['total_lp'].to_numpy()
    labels = [clean_industry_label(name) for name in panel.index]
    colors = [PALETTE[2] if value < 0 else PALETTE[0] for value in totals]
    ax.barh(y_pos, totals, color=colors, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color='k', linewidth=0.8)
    ax.set_title(
        f'{label}  |  croissance agr\\\'eg\\\'ee : {format_fr_number(total_lp_panel, 2)}',
        loc='left', fontsize=11.5, fontweight='bold', color=PALETTE[0], pad=6
    )
    ax.grid(True, which='major', axis='x', color='gray', linestyle=':', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    for idx, value in enumerate(totals):
        if value >= 0:
            x_text = value + label_pad
            ha = 'left'
        else:
            x_text = value - label_pad
            ha = 'right'
        ax.text(
            x_text,
            idx,
            format_fr_number(value, 2),
            fontsize=8.5,
            ha=ha,
            va='center',
            color='k',
        )

axes[-1].set_xlabel(
    'Contribution annualis\\\'ee \\`a la croissance de la productivit\\\'e du travail (p.p.)',
    fontsize=11,
)
for ax in axes:
    ax.set_xlim(-x_bound, x_bound)
    ax.set_xticks(xticks)
    ax.set_xticklabels([format_fr_number(tick, 2) for tick in xticks], fontsize=10)

finalize_figure(fig, None, FIG_DIR / 'note_hulten_contributors.png')
print('Figure 3: industry LP contributors by subperiod saved.')
for label, panel, _ in panel_data:
    print(f'  {label}: top positive contributors')
    for name, row in panel.nlargest(3, 'total_lp').iterrows():
        clean_name = re.sub(r'\s*\[.*?\]', '', name)
        print(f'    {clean_name}: total={row["total_lp"]:+.2f} pp')

########################################################################
# 10. Figure 4: Baumol scatter (VA share change vs TFP growth)         #
########################################################################

# For each industry, compute:
# x = cumulative TFP growth from 1961 to 2019 (sum of d ln A_i, in log points x 100)
# y = change in nominal VA share (s_{2019} - s_{1961}, in percentage points)
# The expected negative correlation is the Baumol effect: high-TFP-growth
# industries see falling relative prices and declining nominal VA shares.
s_1961 = df[df['year'] == 1961].set_index('naics')['s']
s_2019 = df[df['year'] == 2019].set_index('naics')['s']
cum_tfp_by_industry = df[df['year'] > 1961].groupby('naics')['tfp_growth'].sum()

scatter_data = pd.DataFrame({
    'cum_tfp': 100 * cum_tfp_by_industry,
    'delta_s': 100 * (s_2019 - s_1961)            # percentage points
}).dropna()

fig, ax = setup_figure()

ax.scatter(scatter_data['cum_tfp'], scatter_data['delta_s'],
           color=PALETTE[0], s=50, alpha=0.7, zorder=3,
           edgecolors='white', linewidth=0.5)

# OLS regression line spanning the full x-axis domain
z = np.polyfit(scatter_data['cum_tfp'], scatter_data['delta_s'], 1)

# Draw regression line after autoscaling so it spans the full domain
xlim = ax.get_xlim()
x_fit = np.array(xlim)
ax.plot(x_fit, z[0] * x_fit + z[1], '-', color=PALETTE[1], linewidth=1.5, zorder=2)
ax.set_xlim(xlim)

ax.set_xlabel(r'Variation logarithmique cumul\'ee de la PTF, 1961--2019 ($\times 100$)', fontsize=11)
ax.xaxis.set_label_coords(0.5, -0.1)
ax.set_ylabel(r'$\Delta$ part de la VA (p.p.)', fontsize=11, rotation=0, ha='left')
ax.yaxis.set_label_coords(0, 1.02)
ax.grid(True, which='major', axis='both', color='gray', linestyle=':', linewidth=0.5)
ax.tick_params(axis='both', labelsize=11)

finalize_figure(fig, ax, FIG_DIR / 'note_baumol_scatter.png')

########################################################################
# 11. Figure 5: Broad-sector change in productivity contributions      #
########################################################################

# Aggregate the value-added-weighted industry TFP contributions to broad
# StatsCan sectors and compare 1980--2000 with 2000--2019. The figure
# preserves the raw TFP accounting because it sums the original
# within-industry and Baumol terms inside each broad sector.
pre_contrib = industry_tfp_contrib(df, 1980, 2000, 's_1980')[['within_tfp', 'baumol_tfp']].copy()
post_contrib = industry_tfp_contrib(df, 2000, 2019, 's_2000')[['within_tfp', 'baumol_tfp']].copy()

for contrib in (pre_contrib, post_contrib):
    contrib['sector_fr'] = contrib.index.map(STATSCAN_SECTOR_FR)
    assert contrib['sector_fr'].notna().all(), 'Missing StatsCan broad-sector mapping'

pre_sector = pre_contrib.groupby('sector_fr')[['within_tfp', 'baumol_tfp']].sum()
post_sector = post_contrib.groupby('sector_fr')[['within_tfp', 'baumol_tfp']].sum()
broad_change = post_sector.subtract(pre_sector, fill_value=0.0)
broad_change['total_change'] = broad_change['within_tfp'] + broad_change['baumol_tfp']
broad_change = broad_change.sort_values('total_change')

aggregate_tfp_change = (
    (within[3] + baumol[3]) - (within[2] + baumol[2])
)
assert abs(broad_change['total_change'].sum() - aggregate_tfp_change) < 1e-10, (
    'Broad-sector TFP contributions do not add up to the aggregate change'
)

clean_labels = [clean_statscan_sector_label(label) for label in broad_change.index]
y_pos = np.arange(len(broad_change))

fig, ax = plt.subplots(figsize=(8.4, 9.2))
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

totals = broad_change['total_change'].to_numpy()
colors = [PALETTE[2] if value < 0 else PALETTE[1] for value in totals]
ax.barh(y_pos, totals, color=colors, height=0.66)

bound = np.max(np.abs(totals))
tick_step = 0.1 if bound <= 0.6 else 0.2
xmin = tick_step * np.floor((totals.min() - 0.08) / tick_step)
xmax = tick_step * np.ceil((totals.max() + 0.08) / tick_step)
xticks = np.arange(xmin, xmax + 0.001, tick_step)
label_pad = max(0.03 * max(abs(xmin), abs(xmax)), 0.025)

for idx, value in enumerate(totals):
    if value >= 0:
        x_text = value + label_pad
        ha = 'left'
    else:
        x_text = value - label_pad
        ha = 'right'
    ax.text(
        x_text,
        idx,
        format_fr_number(value, 2),
        fontsize=8.5,
        ha=ha,
        va='center',
        color='k',
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(clean_labels, fontsize=9.5)
ax.invert_yaxis()
ax.axvline(0, color='k', linewidth=0.8)
ax.grid(True, which='major', axis='x', color='gray', linestyle=':', linewidth=0.5)

ax.set_xlabel(
    r'Variation de la contribution de la PTF sectorielle pond\'er\'ee (p.p.)',
    fontsize=11,
)
ax.tick_params(axis='x', labelsize=10.5)
ax.set_xlim(xmin, xmax)
ax.set_xticks(xticks)
ax.set_xticklabels([format_fr_number(tick, 1) for tick in xticks], fontsize=10.5)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)

finalize_figure(fig, ax, FIG_DIR / 'note_tfp_slowdown.png')
print('Figure 5: Broad-sector TFP contribution change saved.')
print('  Broad sectors that became larger drags after 2000:')
for label, row in broad_change.head(5).iterrows():
    print(f'    {label}: total={row["total_change"]:+.2f} pp')
print('  Broad sectors that improved their contribution after 2000:')
for label, row in broad_change.tail(5).sort_values('total_change', ascending=False).iterrows():
    print(f'    {label}: total={row["total_change"]:+.2f} pp')

########################################################################
# 12. LaTeX table: Summary decomposition                                #
########################################################################

def fmt(v):
    """Format a growth rate for the LaTeX table (e.g., '1.28')."""
    return format_fr_number(v, 2)

def fmt_bold(v):
    """Format a growth rate with bold navy for the 2000-2019 column."""
    return r'\textbf{' + format_fr_number(v, 2) + '}'

def row(label, vals, bold_last=True):
    """Build a table row with optional bold last column."""
    cells = [fmt(v) for v in vals[:3]]
    cells.append(fmt_bold(vals[3]) if bold_last else fmt(vals[3]))
    return label + ' & ' + ' & '.join(cells) + r' \\'

with open(TAB_DIR / 'note_decomposition.tex', 'w') as f:
    lines = [
        r'\begin{table}[tbp]',
        r'\centering',
        r'\sffamily',
        r'\renewcommand{\arraystretch}{1.3}',
        r'\begin{threeparttable}',
        r"\caption{D\'ecomposition de la croissance de la productivit\'e du travail (\%)}",
        r'\label{tab:note_decomposition}',
        r'\begin{tabular}{l*{4}{c}}',
        r'\toprule',
        r'& 1961--2019 & 1961--1980 & 1980--2000 & \textbf{2000--2019} \\',
        r'\midrule',
        row(r'$\Delta \ln(Y/H)$', lp),
        row(r'\quad PTF intra-sectorielle', within),
        row(r"\quad Parts sectorielles", baumol),
        row(r'\quad Capital par heure ($K/H$)', capital),
        row(r'\quad Composition du travail', labor_composition),
        row(r"\quad \'Ecart d'agr\'egation", recon),
        r'\bottomrule',
        r'\end{tabular}',
        r'\begin{tablenotes}\footnotesize',
        r"\item \textit{Note}\,: Croissance annuelle moyenne en points de "
        r"pourcentage. Source\,: Statistique Canada, tableau 36-10-0217-01.",
        r'\end{tablenotes}',
        r'\end{threeparttable}',
        r'\end{table}'
    ]
    f.write('\n'.join(lines))

with open(TAB_DIR / 'note_decomposition_kl.tex', 'w') as f:
    lines = [
        r'\begin{table}[tbp]',
        r'\centering',
        r'\sffamily',
        r'\renewcommand{\arraystretch}{1.3}',
        r'\begin{threeparttable}',
        r"\caption{D\'ecomposition alternative de la croissance annuelle moyenne de la productivit\'e du travail avec $K/L$ (\%)}",
        r'\label{tab:note_decomposition_kl}',
        r'\begin{tabular}{l*{4}{c}}',
        r'\toprule',
        r'& 1961--2019 & 1961--1980 & 1980--2000 & \textbf{2000--2019} \\',
        r'\midrule',
        row(r'$\Delta \ln(Y/H)$', lp),
        row(r'\quad PTF intra-sectorielle', within),
        row(r"\quad Parts sectorielles", baumol),
        row(r'\quad Capital par unit\'e de travail ($K/L$)', kl_c),
        row(r'\quad Services de travail par heure', services_per_hour),
        row(r"\quad \'Ecart d'agr\'egation", recon),
        r'\bottomrule',
        r'\end{tabular}',
        r'\begin{tablenotes}\footnotesize',
        r"\item \textit{Note}\,: Le capital est rapport\'e aux services de travail ($L$). "
        r"La croissance des services de travail par heure ($H$) est pr\'esent\'ee s\'epar\'ement. "
        r"Source\,: Statistique Canada, tableau 36-10-0217-01.",
        r'\end{tablenotes}',
        r'\end{threeparttable}',
        r'\end{table}'
    ]
    f.write('\n'.join(lines))

########################################################################
# 13. PWT 11.0 international comparison                                 #
########################################################################

print('\n--- PWT 11.0 OECD Comparison ---')

PWT_VERSION = '11.0'
PWT_URL = 'https://dataverse.nl/api/access/datafile/554030'
PWT_START, PWT_END = 2000, 2019
PWT_LEVEL_YEAR = 2019
pwt_path = DATA_DIR / 'pwt110.dta'

# Current OECD members, used for the cross-sectional level comparison in 2019.
OECD_CURRENT_CODES = [
    'AUS', 'AUT', 'BEL', 'CAN', 'CHL', 'COL', 'CRI', 'CZE', 'DNK', 'EST',
    'FIN', 'FRA', 'DEU', 'GRC', 'HUN', 'ISL', 'IRL', 'ISR', 'ITA', 'JPN',
    'KOR', 'LVA', 'LTU', 'LUX', 'MEX', 'NLD', 'NZL', 'NOR', 'POL', 'PRT',
    'SVK', 'SVN', 'ESP', 'SWE', 'CHE', 'TUR', 'GBR', 'USA',
]

# Original OECD members (1961), kept for the historical rank comparison.
OECD_ORIGINAL_CODES = [
    'AUT', 'BEL', 'CAN', 'DNK', 'FRA', 'DEU', 'GRC', 'ISL', 'IRL', 'ITA',
    'LUX', 'NLD', 'NOR', 'PRT', 'ESP', 'SWE', 'CHE', 'TUR', 'GBR', 'USA',
]

COUNTRY_FR = {
    'AUS': 'Australie',
    'AUT': 'Autriche',
    'BEL': 'Belgique',
    'CAN': r'\textbf{Canada}',
    'CHE': 'Suisse',
    'CHL': 'Chili',
    'COL': 'Colombie',
    'CRI': 'Costa Rica',
    'CZE': 'Tchéquie',
    'DEU': 'Allemagne',
    'DNK': 'Danemark',
    'ESP': 'Espagne',
    'EST': 'Estonie',
    'FIN': 'Finlande',
    'FRA': 'France',
    'GBR': 'Royaume-Uni',
    'GRC': 'Grèce',
    'HUN': 'Hongrie',
    'IRL': 'Irlande',
    'ISL': 'Islande',
    'ISR': 'Israël',
    'ITA': 'Italie',
    'JPN': 'Japon',
    'KOR': 'Corée du Sud',
    'LTU': 'Lituanie',
    'LUX': 'Luxembourg',
    'LVA': 'Lettonie',
    'MEX': 'Mexique',
    'NLD': 'Pays-Bas',
    'NOR': 'Norvège',
    'NZL': 'Nouvelle-Zélande',
    'POL': 'Pologne',
    'PRT': 'Portugal',
    'SVK': 'Slovaquie',
    'SVN': 'Slovénie',
    'SWE': 'Suède',
    'TUR': 'Turquie',
    'USA': 'États-Unis',
}

if not pwt_path.exists():
    print(f'Downloading Penn World Table {PWT_VERSION}...')
    urllib.request.urlretrieve(PWT_URL, pwt_path)
    print(f'  Saved ({pwt_path.stat().st_size / 1e6:.1f} MB)')
else:
    print(f'Using cached PWT {PWT_VERSION}: {pwt_path}')

pwt = pd.read_stata(pwt_path)
pwt_oecd = pwt[pwt['countrycode'].isin(OECD_CURRENT_CODES)].copy()

# --- Table 2: 2019 level comparison ---
p19 = pwt_oecd[pwt_oecd['year'] == PWT_LEVEL_YEAR][
    ['countrycode', 'country', 'cgdpo', 'emp', 'avh', 'ck', 'ctfp', 'labsh']
].copy()
p19 = p19.dropna(subset=['cgdpo', 'emp', 'avh', 'ck', 'ctfp', 'labsh'])
p19 = p19[(p19[['cgdpo', 'emp', 'avh', 'ck', 'ctfp']] > 0).all(axis=1)].copy()

# For cross-country levels at a single date, use cgdpo rather than rgdpo.
# PWT's ck is a cross-sectional current-PPP measure of capital services
# (normalized to USA = 1), and ctfp is the corresponding direct TFP level
# measure. Both are usable for relative levels but not for time-series
# growth accounting.
p19['yl'] = p19['cgdpo'] / (p19['emp'] * p19['avh'])
p19['ky'] = p19['ck'] / p19['cgdpo']
p19['kl'] = p19['ck'] / (p19['emp'] * p19['avh'])
us_row = p19[p19['countrycode'] == 'USA'].iloc[0]
alpha_us = 1 - us_row['labsh']

p19['yl_rel'] = 100 * p19['yl'] / us_row['yl']
p19['tfp_rel'] = 100 * p19['ctfp'] / us_row['ctfp']
p19['ky_rel'] = 100 * p19['ky'] / us_row['ky']
p19['kl_rel'] = 100 * p19['kl'] / us_row['kl']
p19['yl_rank'] = p19['yl_rel'].rank(ascending=False, method='min').astype(int)
p19['tfp_rank'] = p19['tfp_rel'].rank(ascending=False, method='min').astype(int)
p19['ky_rank'] = p19['ky_rel'].rank(ascending=False, method='min').astype(int)
p19['kl_rank'] = p19['kl_rel'].rank(ascending=False, method='min').astype(int)

intl_levels = p19.sort_values('yl_rel', ascending=False).reset_index(drop=True)

print(f'PWT level data available for {len(intl_levels)}/{len(OECD_CURRENT_CODES)} OECD countries')
print(f'  US alpha = {alpha_us:.3f}, amplification = {1/(1-alpha_us):.3f}')
ca_lev = intl_levels[intl_levels['countrycode'] == 'CAN'].iloc[0]
print(f'  Canada: Y/L={ca_lev["yl_rel"]:.0f}, '
      f'TFP={ca_lev["tfp_rel"]:.0f}, '
      f'K/Y={ca_lev["ky_rel"]:.0f}, K/L={ca_lev["kl_rel"]:.0f}, '
      f'rangs=({int(ca_lev["yl_rank"])}, {int(ca_lev["tfp_rank"])}, '
      f'{int(ca_lev["ky_rank"])}, {int(ca_lev["kl_rank"])})/{len(intl_levels)}')

# --- Figure 5: Rank change in labor productivity levels, 2000 vs 2019 ---
rank_years = [2000, 2019]
rank_frames = []
for year in rank_years:
    py = pwt_oecd[(pwt_oecd['countrycode'].isin(OECD_ORIGINAL_CODES)) &
                  (pwt_oecd['year'] == year)][['countrycode', 'country', 'cgdpo', 'emp', 'avh']].copy()
    py = py.dropna(subset=['cgdpo', 'emp', 'avh'])
    py = py[(py[['cgdpo', 'emp', 'avh']] > 0).all(axis=1)].copy()
    py['yl'] = py['cgdpo'] / (py['emp'] * py['avh'])
    py['rank'] = py['yl'].rank(ascending=False, method='min').astype(int)
    py = py[['countrycode', 'rank']].rename(columns={'rank': f'rank_{year}'})
    rank_frames.append(py)

rank_compare = rank_frames[0].merge(rank_frames[1], on='countrycode', how='inner')
rank_compare = rank_compare.sort_values('rank_2019').reset_index(drop=True)

fig, ax = plt.subplots(figsize=(8, 7.5))
fig.patch.set_alpha(0.0)
ax.patch.set_alpha(0.0)

for _, r in rank_compare.iterrows():
    code = r['countrycode']
    x = [0, 1]
    y = [r['rank_2000'], r['rank_2019']]
    if code == 'CAN':
        color = PALETTE[0]
        lw = 2.8
        alpha = 1.0
        zorder = 3
    else:
        color = '0.75'
        lw = 1.1
        alpha = 0.9
        zorder = 1
    ax.plot(x, y, color=color, linewidth=lw, alpha=alpha, zorder=zorder)
    ax.scatter(x, y, color=color, s=28 if code == 'CAN' else 16, alpha=alpha, zorder=zorder)

can_rank = rank_compare[rank_compare['countrycode'] == 'CAN'].iloc[0]
ax.text(-0.08, can_rank['rank_2000'], 'Canada', color=PALETTE[0],
        fontsize=11, fontweight='bold', ha='right', va='center')
ax.text(1.08, can_rank['rank_2019'], 'Canada', color=PALETTE[0],
        fontsize=11, fontweight='bold', ha='left', va='center')
ax.text(-0.08, can_rank['rank_2000'] - 0.55, f'{format_fr_rank(can_rank["rank_2000"])} rang',
        color=PALETTE[0], fontsize=9, ha='right', va='center')
ax.text(1.08, can_rank['rank_2019'] - 0.55, f'{format_fr_rank(can_rank["rank_2019"])} rang',
        color=PALETTE[0], fontsize=9, ha='left', va='center')

ax.text(0.00, 0.75, '2000', fontsize=12, fontweight='bold', ha='center', va='bottom')
ax.text(0.94, 0.75, '2019', fontsize=12, fontweight='bold', ha='center', va='bottom')
ax.set_xlim(-0.35, 1.35)
ax.set_ylim(len(rank_compare) + 0.5, 0.5)
ax.set_xticks([])
ax.set_yticks(range(1, len(rank_compare) + 1))
ax.set_yticklabels([f'{i}' for i in range(1, len(rank_compare) + 1)], fontsize=9)
ax.set_ylabel('Rang de productivit\'e du travail', fontsize=11)
ax.grid(True, axis='y', color='0.88', linestyle=':', linewidth=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)

finalize_figure(fig, ax, FIG_DIR / 'note_oecd_rankings.png', source='Penn World Table 11.0')
print('Figure 5: Original OECD labor-productivity rankings saved.')
print(f'  Canada rank: {int(can_rank["rank_2000"])} in 2000 -> {int(can_rank["rank_2019"])} in 2019')

# --- Table 3: LP growth decomposition, 2000-2019 ---
# For time-series growth accounting, use rkna rather than ck. rkna is the
# PWT time-series measure of capital services at constant national prices.
required_years = set(range(PWT_START, PWT_END + 1))
intl_growth_rows = []
for code in OECD_ORIGINAL_CODES:
    g = pwt_oecd[(pwt_oecd['countrycode'] == code) &
                 (pwt_oecd['year'] >= PWT_START) &
                 (pwt_oecd['year'] <= PWT_END)][
        ['countrycode', 'country', 'year', 'rgdpo', 'emp', 'avh', 'rkna']
    ].copy()
    if set(g['year']) != required_years:
        continue
    g = g.dropna(subset=['rgdpo', 'emp', 'avh', 'rkna']).sort_values('year')
    if len(g) != len(required_years):
        continue
    if (g[['rgdpo', 'emp', 'avh', 'rkna']] <= 0).any().any():
        continue

    g['yl'] = g['rgdpo'] / (g['emp'] * g['avh'])
    g['ky'] = g['rkna'] / g['rgdpo']
    lp_ann = 100 * (np.log(g['yl'].iloc[-1]) - np.log(g['yl'].iloc[0])) / (PWT_END - PWT_START)
    ky_growth = 100 * (np.log(g['ky'].iloc[-1]) - np.log(g['ky'].iloc[0])) / (PWT_END - PWT_START)
    ky_ann = 100 * (alpha_us / (1 - alpha_us)) * (
        np.log(g['ky'].iloc[-1]) - np.log(g['ky'].iloc[0])
    ) / (PWT_END - PWT_START)
    prod_ann = lp_ann - ky_ann

    intl_growth_rows.append({
        'countrycode': code,
        'country': g['country'].iloc[0],
        'lp_growth': lp_ann,
        'prod_term': prod_ann,
        'ky_term': ky_ann,
        'ky_growth': ky_growth,
    })

intl_growth = pd.DataFrame(intl_growth_rows).sort_values('lp_growth', ascending=False).reset_index(drop=True)
intl_growth['lp_rank'] = np.arange(1, len(intl_growth) + 1)

print('\n--- PWT LP Growth Decomposition ---')
print(f'PWT growth data available for {len(intl_growth)}/{len(OECD_ORIGINAL_CODES)} OECD countries')
if not intl_growth.empty and (intl_growth['countrycode'] == 'CAN').any():
    ca_growth = intl_growth[intl_growth['countrycode'] == 'CAN'].iloc[0]
    print(f'  Canada: LP={ca_growth["lp_growth"]:+.2f}, '
          f'PTF={ca_growth["prod_term"]:+.2f}, '
          f'K/Y term={ca_growth["ky_term"]:+.2f} '
          f'({int(ca_growth["lp_rank"])}/{len(intl_growth)})')

########################################################################
# 14. LaTeX tables: International comparison                            #
########################################################################

with open(TAB_DIR / 'note_lp_levels.tex', 'w') as f:
    lines = [
        r'\begin{table}[H]',
        r'\centering',
        r'\sffamily',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{4.4pt}',
        r'\renewcommand{\arraystretch}{1.03}',
        r'\begin{threeparttable}',
        r"\caption{Niveaux relatifs et rangs dans l'OCDE en 2019 (États-Unis = 100)}",
        r'\label{tab:note_lp_levels}',
        r'\begin{tabular}{l *{4}{rr}}',
        r'\toprule',
        r'& \multicolumn{2}{c}{$Y/L$} & \multicolumn{2}{c}{PTF} & \multicolumn{2}{c}{$K/Y$} & \multicolumn{2}{c}{$K/L$} \\',
        r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}',
        r'& Ratio & Rang & Ratio & Rang & Ratio & Rang & Ratio & Rang \\',
        r'\midrule',
    ]
    for _, r in intl_levels.iterrows():
        code = r['countrycode']
        name = COUNTRY_FR.get(code, r['country']).replace('&', r'\&')
        if code == 'CAN':
            lines.append(
                f'{name} & \\textbf{{{format_fr_number(r["yl_rel"], 0)}}} '
                f'& \\textbf{{{int(r["yl_rank"])}}} '
                f'& \\textbf{{{format_fr_number(r["tfp_rel"], 0)}}} '
                f'& \\textbf{{{int(r["tfp_rank"])}}} '
                f'& \\textbf{{{format_fr_number(r["ky_rel"], 0)}}} '
                f'& \\textbf{{{int(r["ky_rank"])}}} '
                f'& \\textbf{{{format_fr_number(r["kl_rel"], 0)}}} '
                f'& \\textbf{{{int(r["kl_rank"])}}} \\\\'
            )
        else:
            lines.append(
                f'{name} & {format_fr_number(r["yl_rel"], 0)} & {int(r["yl_rank"])} '
                f'& {format_fr_number(r["tfp_rel"], 0)} & {int(r["tfp_rank"])} '
                f'& {format_fr_number(r["ky_rel"], 0)} & {int(r["ky_rank"])} '
                f'& {format_fr_number(r["kl_rel"], 0)} & {int(r["kl_rank"])} \\\\'
            )
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\begin{tablenotes}\footnotesize',
        r"\item \textit{Note}\,: Ratios relatifs aux États-Unis ($=100$) et rangs calculés sur 38 membres de l'OCDE. "
        r"Les colonnes sont comparables comme ratios relatifs, mais elles ne correspondent pas au même objet économique\: "
        r"$Y/L$ et $K/L$ sont des niveaux par heure, la PTF est un indice de niveau, et $K/Y$ un ratio capital/production. "
        r"Voir l'annexe pour les définitions et les détails de construction. "
        r"Source\,: Penn World Table 11.0.",
        r'\end{tablenotes}',
        r'\end{threeparttable}',
        r'\end{table}'
    ]
    f.write('\n'.join(lines))

print(f'Table 2 (OECD levels) saved to {TAB_DIR / "note_lp_levels.tex"}')

with open(TAB_DIR / 'note_international.tex', 'w') as f:
    lines = [
        r'\begin{table}[tbp]',
        r'\centering',
        r'\sffamily',
        r'\footnotesize',
        r'\renewcommand{\arraystretch}{1.06}',
        r'\begin{threeparttable}',
        r"\caption{D\'ecomposition de la croissance annuelle moyenne de la productivit\'e du travail, membres originels de l'OCDE, 2000--2019 (\%)}",
        r'\label{tab:note_international}',
        r'\begin{tabular}{l *{4}{r}}',
        r'\toprule',
        r"& $\Delta \ln(Y/L)$ & Terme prod.\ r\'esid. & Terme $K/Y$ & Rang \\",
        r'\midrule',
    ]
    for _, r in intl_growth.iterrows():
        code = r['countrycode']
        name = COUNTRY_FR.get(code, r['country']).replace('&', r'\&')
        if code == 'CAN':
            lines.append(
                f'{name} & \\textbf{{{format_fr_number(r["lp_growth"], 2)}}} '
                f'& \\textbf{{{format_fr_number(r["prod_term"], 2)}}} '
                f'& \\textbf{{{format_fr_number(r["ky_term"], 2)}}} '
                f'& \\textbf{{{int(r["lp_rank"])}}} \\\\'
            )
        else:
            lines.append(
                f'{name} & {format_fr_number(r["lp_growth"], 2)} & {format_fr_number(r["prod_term"], 2)} '
                f'& {format_fr_number(r["ky_term"], 2)} & {int(r["lp_rank"])} \\\\'
            )
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\begin{tablenotes}\footnotesize',
        r"\item \textit{Note}\,: Croissance annuelle moyenne en points de pourcentage, 2000--2019. "
        r"Pour chaque pays, la d\'ecomposition suit l'identit\'e agr\'eg\'ee "
        r"$\Delta \ln(Y/L) = \text{Terme prod.\ r\'esid.} + \frac{\bar\alpha}{1-\bar\alpha}\Delta \ln(K/Y)$, "
        r"en utilisant la m\^eme part de capital de r\'ef\'erence que dans le tableau~\ref{tab:note_lp_levels}, "
        r"soit la part du capital am\'ericaine en 2019. Le terme de productivit\'e est obtenu "
        r"comme r\'esidu afin d'assurer l'identit\'e. $Y/L$ est calcul\'e \`a partir de "
        r"$rgdpo/(emp \times avh)$ et le terme $K/Y$ \`a partir de $rkna/rgdpo$, o\`u $rkna$ "
        r"mesure les services du capital en prix nationaux constants. Le classement "
        r"et le terme r\'esiduel restent sensibles au concept de PIB retenu dans la PWT; "
        r"ce tableau doit donc \^etre lu comme un exercice de contexte plut\^ot que "
        r"comme une d\'ecomposition structurelle d\'efinitive. "
        r"\'Echantillon\,: 20 membres originels de l'OCDE. "
        r"Source\,: Penn World Table 11.0.",
        r'\end{tablenotes}',
        r'\end{threeparttable}',
        r'\end{table}'
    ]
    f.write('\n'.join(lines))

print(f'Table 3 (OECD LP growth decomposition) saved to {TAB_DIR / "note_international.tex"}')

with open(TAB_DIR / 'note_numbers.tex', 'w') as f:
    lines = [
        r'\newcommand{\LPGrowthMid}{' + format_fr_number(lp[2], 2) + r'}',
        r'\newcommand{\LPGrowthLate}{' + format_fr_number(lp[3], 2) + r'}',
        r'\newcommand{\LPSlowdownMidLate}{' + format_fr_number(lp_slowdown_mid_late, 2) + r'}',
        r'\newcommand{\WithinSlowdownMidLate}{' + format_fr_number(within[2] - within[3], 2) + r'}',
        r'\newcommand{\TFPSlowdownCost}{' + format_fr_number(annualize(yearly, 'tfp_cost', 1980, 2000) - annualize(yearly, 'tfp_cost', 2000, 2019), 3) + '}',
        r'\newcommand{\TFPSlowdownNetwork}{' + format_fr_number(annualize(yearly, 'tfp_network', 1980, 2000) - annualize(yearly, 'tfp_network', 2000, 2019), 3) + '}',
        r'\newcommand{\ReallocationWorseningMidLate}{' + format_fr_number(baumol[2] - baumol[3], 2) + r'}',
        r'\newcommand{\CounterfactualProductivityGapLate}{' + format_fr_number(counterfactual_productivity_gap_2019, 1) + r'}',
        r'\newcommand{\CapitalContributionMid}{' + format_fr_number(capital[2], 2) + r'}',
        r'\newcommand{\CapitalContributionLate}{' + format_fr_number(capital[3], 2) + r'}',
        r'\newcommand{\CanadaLPRelativeUS}{' + format_fr_number(ca_lev["yl_rel"], 0) + r'}',
        r'\newcommand{\CanadaTFPRelativeUS}{' + format_fr_number(ca_lev["tfp_rel"], 0) + r'}',
        r'\newcommand{\CanadaKYRelativeUS}{' + format_fr_number(ca_lev["ky_rel"], 0) + r'}',
        r'\newcommand{\CanadaKLRelativeUS}{' + format_fr_number(ca_lev["kl_rel"], 0) + r'}',
        r'\newcommand{\CanadaLPRankOECD}{' + format_fr_rank(ca_lev["yl_rank"]) + r'}',
        r'\newcommand{\CanadaTFPRankOECD}{' + format_fr_rank(ca_lev["tfp_rank"]) + r'}',
        r'\newcommand{\CanadaKYRankOECD}{' + format_fr_rank(ca_lev["ky_rank"]) + r'}',
        r'\newcommand{\CanadaKLRankOECD}{' + format_fr_rank(ca_lev["kl_rank"]) + r'}',
        r'\newcommand{\CanadaRankTwoThousand}{' + format_fr_rank(can_rank["rank_2000"]) + r'}',
        r'\newcommand{\CanadaRankTwoThousandNineteen}{' + format_fr_rank(can_rank["rank_2019"]) + r'}',
        r'\newcommand{\CanadaOecdGrowth}{' + format_fr_number(ca_growth["lp_growth"], 2) + r'}',
        r'\newcommand{\CanadaOecdTFP}{' + format_fr_number(ca_growth["prod_term"], 2) + r'}',
        r'\newcommand{\CanadaOecdKY}{' + format_fr_number(ca_growth["ky_term"], 2) + r'}',
        r'\newcommand{\CanadaOecdGrowthRank}{' + format_fr_rank(ca_growth["lp_rank"]) + r'}',
    ]
    f.write('\n'.join(lines))

print(f'Headline numbers saved to {TAB_DIR / "note_numbers.tex"}')
print('\nDone. Figures saved to figures/, tables saved to tables/.')
