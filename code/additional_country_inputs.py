"""National source readers for additional OECD-network productivity comparisons."""

import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

# ANZSIC 2006 divisions and Mexican SCIAN 2018 sectors to the paper's broad groups.
AU_GROUPS = dict(zip('ABCDEFGHIJKLMNRS',
                     ('A','B','C','D-E','F','G','G','I','H','J+M','K+L','K+L','J+M','N','R-S','R-S'),
                     strict=True))
MX_GROUPS = {'11':'A','21':'B','31-33':'C','22':'D-E','23':'F','43-46':'G','48-49':'H',
             '72':'I','51':'J+M','54':'J+M','52':'K+L','53-55':'K+L','56':'N',
             '71':'R-S','811':'R-S','812':'R-S','813':'R-S'}


def australian(inputs):
    """Combine ABS quality-adjusted volume indexes, current GVA and annual factor income."""
    def volume(table):
        sheet = pd.read_excel(inputs/'aus_mfp.xlsx', sheet_name=f'Table {table}', header=5)
        labels = sheet.iloc[:, 0].astype(str).str.split().str[0]
        # The first block of Tables 1 and 9 is quality adjusted, and of Table 14 is labour.
        rows = sheet[labels.isin(AU_GROUPS)].copy()
        rows.index = labels.loc[rows.index]
        rows = rows.loc[~rows.index.duplicated()].iloc[:, 1:]
        rows.columns = [int(str(c)[:4])+1 for c in rows.columns]
        return rows.loc[:,1995:2019].rename_axis(index='source',columns='year').stack()
    def accounts(file, ending, names):
        sheet = pd.read_excel(inputs/file, sheet_name='Data1')
        dates = pd.to_datetime(sheet.iloc[:, 0], format='mixed', errors='coerce').dt.year
        frame = sheet.loc[dates.between(1995,2019), [c for c in sheet.columns if c.endswith(ending)]].copy()
        frame.index = dates[dates.between(1995,2019)].astype(int)
        frame.columns = [names(c.split(';')[0].strip()) for c in frame.columns]
        return frame.loc[:,list(AU_GROUPS)].astype(float).T.rename_axis(index='source',columns='year').stack()
    gva_names = {}
    def gva_code(label):
        m = re.fullmatch(r'(.+) \(([A-S])\)', label)
        if m:
            gva_names[m[1].lower()] = m[2]
            return m[2]
        return label
    va = accounts('aus_gva.xlsx', 'Current prices ;', gva_code)
    income = accounts('aus_income.xlsx', 'Total factor income ;', lambda k:gva_names.get(k.lower(),k))
    share = volume(14).astype(float)
    df = pd.DataFrame(dict(va=va,real_va=volume(8),labor=volume(9),capital=volume(10),
                           labor_cost=share*income,capital_cost=(1-share)*income)).astype(float)
    # Independent published quality-adjusted industry MFP indexes, rounded to two decimals.
    logs = np.log(df[['real_va','labor','capital']]).groupby(level='source').diff()
    mid = (share + share.groupby(level='source').shift()) / 2
    residual = logs.real_va - mid * logs.labor - (1-mid) * logs.capital
    error = 100 * (residual - np.log(volume(1).astype(float)).groupby(level='source').diff())
    if error.abs().max() > 0.12:
        raise ValueError(f'ABS source TFP discrepancy: {error.abs().max():.4f} pp')
    return df.reset_index()


def mexican(inputs, industries=MX_GROUPS):
    """Recover service-volume growth from INEGI's gross-output contributions and cost shares."""
    with ZipFile(inputs/'mex_ptf.zip') as archive:
        def table(number):
            name = f'conjunto_de_datos/conjunto_de_datos_ptf152_295_ptf_{number}2023_r.csv'
            sheet = pd.read_csv(archive.open(name))
            sheet = sheet[sheet.iloc[:,0].str.startswith('Millones de pesos')].copy()
            sheet.index = sheet.iloc[:,0].str.split('|').str[-1].str.split('---').str[0]
            levels = sheet.loc[list(industries),[str(y) for y in range(1995,2020)]].T
            levels.index = levels.index.astype(int)
            return levels.apply(pd.to_numeric)
        index = pd.read_csv(archive.open('conjunto_de_datos/indice.csv'), header=None, names=['file','title'])
        index = index[index.title.str.startswith('Contabilidad del crecimiento|Productividad total')]
        codes = index.title.str.extract(r'\|(?:Sector|Sectores|Subsector) ([0-9-]+):')[0]
        files = index.set_index(codes).file
        # In the revised 2023 ZIP, index entries 72 and 721 are transposed.
        # The four series checked below identify the sector file independently.
        files.at['72'] = files.at['721']
        values = {i:table(i) for i in (152,153,158,159,161,162,164,165,167,168,170,171,172)}
        go, va, labor_cost = values[152], values[167], values[170]
        capital_cost = values[171] + values[172]  # INEGI assigns other net production taxes to capital.
        np.testing.assert_allclose(capital_cost + labor_cost, va, rtol=1e-8, atol=.02)
        def shares(cost):
            return (cost / go).rolling(2).mean()
        frames = []
        for code in industries:
            tab = pd.read_csv(archive.open('conjunto_de_datos/'+files.at[code]))
            tab = tab[tab.iloc[:,0].str.fullmatch(r'.*\|\d{4}', na=False)].copy()
            tab.index = tab.iloc[:,0].str[-4:].astype(int)
            contributions = tab.loc[1996:2019].iloc[:,1:].apply(pd.to_numeric)
            # Independently identify the publisher's arithmetic growth and midpoint share convention.
            checks = [('Energía',158,159),('Materiales',161,162),('Servicios',164,165)]
            for col, nominal, real in checks:
                implied = 100 * values[real][code].pct_change() * shares(values[nominal])[code]
                np.testing.assert_allclose(implied.loc[1996:], contributions[col], atol=.0005)
            np.testing.assert_allclose(100*values[153][code].pct_change().loc[1996:],
                                       contributions['Valor de producción'], atol=.0005)
            df = pd.DataFrame(dict(va=va[code],real_va=values[168][code],labor_cost=labor_cost[code],
                                   capital_cost=capital_cost[code]))
            for quantity, col, costs in [('capital','Servicios de capital total',capital_cost),
                                         ('labor','Servicios laborales totales',labor_cost)]:
                gross_growth = 1 + contributions[col] / (100 * shares(costs)[code].loc[1996:])
                if not np.isfinite(gross_growth).all() or (gross_growth <= 0).any():
                    raise ValueError(f'Invalid {quantity} growth for Mexican sector {code}')
                df[quantity] = pd.concat([pd.Series({1995:1.}),gross_growth]).cumprod()
            frames.append(df.rename_axis('year').reset_index().assign(source=code))
        return pd.concat(frames, ignore_index=True)


def asian_workbook(path, sheets, key_col, fiscal=False):
    columns = {}
    for sheet, name in sheets.items():
        frame = pd.read_excel(path, sheet_name=sheet)
        frame = frame[frame.iloc[:,key_col].notna()].set_index(frame.columns[key_col])
        years = {}
        for c in frame.columns:
            year = re.fullmatch(r'_?(\d{4})(?:-{1,2}\d{2})?',str(c))
            if year:
                years[c] = int(year[1]) + int(fiscal)
        series = frame[list(years)].rename(columns=years)
        series.index = series.index.map(str).str.removesuffix('.0')
        columns[name] = series.rename_axis(index='source',columns='year').stack()
    return pd.DataFrame(columns).apply(pd.to_numeric, errors='coerce').reset_index()


ASIA_SHEETS = {'VA':'va','VA_QI':'real_va','LAB':'labor_cost','CAP':'capital_cost',
               'LAB_QI':'labor','CAP_QI':'capital'}
# ISIC Rev.3 utilities, manufacturing, transport/communications, business and other services
# are pooled in Korea to keep publishing, telecommunications and recycling across revisions.
REST = 'C+DE+H+JMN+RS'
KOREA = {'AtB':'A','C':'B','F':'F','50':'G','51':'G','52':'G','H':'I','J':'K+L','70':'K+L',
         **dict.fromkeys(('D','E','60t63','64','71t74','O'), REST)}
TAIWAN = {'2':'B','17':'F','18':'G','19':'G','20':'G','21':'I','24':'K+L','25':'K+L'}
INDIA = {'1':'A','2':'B','17':'F','18':'G','19':'I'}


def indian(inputs):
    fields = {'VA_current price':'va','VA_constant price':'real_va','LAB_Input':'labor',
              'CAP_service':'capital','LAB_share_VA':'sl','CAP_share_VA':'sk'}
    d = asian_workbook(inputs/'india.xlsx',fields,0,fiscal=True)
    d = d[d.source.isin(INDIA)].copy()
    np.testing.assert_allclose(d.sl + d.sk, 1)
    d['va'] *= 10  # INR crore to INR millions.
    d['labor_cost'], d['capital_cost'] = d.va*d.sl, d.va*d.sk
    return d


def russian(inputs):
    """December 2019 Russia KLEMS release, in millions of redenominated rubles."""
    data = pd.read_excel(inputs/'russia.xlsx', 'DATA', dtype={'code': str})
    data = data[data.Variable.isin(ASIA_SHEETS) & data.code.isin(KOREA)]
    years = [f'_{year}' for year in range(1995, 2017)]
    long = data.melt(id_vars=['code', 'Variable'], value_vars=years, var_name='year')
    long['year'] = long.year.str[1:].astype(int)
    raw = long.pivot(index=['code', 'year'], columns='Variable', values='value')
    raw = raw.rename(columns=ASIA_SHEETS).rename_axis(index=['source', 'year'])
    # The workbook reports old RUB billions before 1998 and new RUB millions thereafter.
    # Both equal one million new RUB. No additional rescaling is needed.
    np.testing.assert_allclose(raw.labor_cost + raw.capital_cost, raw.va, atol=.00001)
    return raw.reset_index()
