"""Country and industry definitions for the EU KLEMS basic growth accounts."""

from europe_industries import EU_GROUPS, OECD_SECTIONS

ISO = dict(zip(
    'AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE UK US JP'.split(),
    'AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE GBR USA JPN'.split(),
    strict=True))

# National expenditures are expressed in the source release's units. Before euro
# adoption WDI gives old currency per USD; convert that series to fixed-euro units.
# Eurostat ert_h_esms, official adoption years and national units per euro.
FIXED_EURO = {
    'AUT': (1999, 13.7603), 'BEL': (1999, 40.3399), 'DEU': (1999, 1.95583),
    'ESP': (1999, 166.386), 'FIN': (1999, 5.94573), 'FRA': (1999, 6.55957),
    'IRL': (1999, 0.787564), 'ITA': (1999, 1936.27), 'LUX': (1999, 40.3399),
    'NLD': (1999, 2.20371), 'PRT': (1999, 200.482), 'GRC': (2001, 340.750),
    'SVN': (2007, 239.640), 'CYP': (2008, 0.585274), 'MLT': (2008, 0.429300),
    'SVK': (2009, 30.1260), 'EST': (2011, 15.6466), 'LVA': (2014, 0.702804),
    'LTU': (2015, 3.45280), 'HRV': (2023, 7.53450),
}

BASIC = {g: (g,) for g in EU_GROUPS}
BASIC.update({'J+M': ('J', 'M'), 'K+L': ('K', 'L')})
POOLED = {g: v for g, v in BASIC.items() if g not in ('J+M', 'N')}
POOLED['J+M+N'] = ('J', 'M-N')


def network_mapping(pooled):
    return {s: 'J+M+N' if pooled and g in ('J+M', 'N') else g
            for s, g in OECD_SECTIONS.items()}
