"""U.S. domestic make/use network for the matched 1980–2019 comparison."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bilateral_industries import BEA_GROUPS, CROSSWALK
from industry_accounts import network_weights


def read_matrix(book, year):
    sheet = pd.read_excel(book, sheet_name=str(year), header=None, keep_default_na=False)
    header = 6 if year < 1997 else 5
    codes = sheet.iloc[header, 2:].astype(str)
    table = sheet.iloc[7:, 2:].copy()
    table.columns = codes
    table.index = sheet.iloc[7:, 0].astype(str)
    return table


def numbers(table):
    # BEA omits zero-valued cells. Select identifier rows and columns before conversion.
    return table.mask(table.isin(['...', '']), 0).astype(float)


def us_network_matrices(data_dir, panel, start=1980):
    """Use supplier industry rows and purchaser columns; inputs are in millions of USD."""
    old_make = pd.ExcelFile(data_dir / 'IOMake_Before_Redefinitions_1963-1996_Summary.xlsx')
    old_use = pd.ExcelFile(data_dir / 'IOUse_Before_Redefinitions_PRO_1963-1996_Summary.xlsx')
    with ZipFile(data_dir / 'us_bea_io_1997_2023.zip') as archive:
        def workbook(kind):
            name = f'IO{kind}_Before_Redefinitions_PRO_1997-2023_Summary.xlsx'
            return pd.ExcelFile(BytesIO(archive.read(name)))
        new_make, new_use = workbook('Make'), workbook('Use')
    imports = pd.ExcelFile(data_dir / 'us_bea_imports_1997_2023.xlsx')
    for year in range(start, 2020):
        make = read_matrix(old_make if year < 1997 else new_make, year)
        use = read_matrix(old_use if year < 1997 else new_use, year)
        # BEA industries outside the sample still supply commodities. Include their
        # output in market-share denominators, as well as own-industry deliveries.
        all_ind = list(make.index[:make.index.get_loc('GSLE') + 1])
        commodities = list(make.columns[:make.columns.get_loc('Other') + 1])
        matched = [code for code in all_ind if code in BEA_GROUPS]
        production = numbers(make.loc[all_ind, commodities])
        output = production.loc[matched].sum(axis=1).groupby(BEA_GROUPS).sum()
        buyer_use = numbers(use.loc[commodities, matched])
        supply = production.sum(axis=0)
        if year < 1997:
            # Imports are a negative final-use column in historical producer values.
            supply = supply - numbers(use.loc[commodities, 'F050'])
        else:
            imported_use = numbers(read_matrix(imports, year).loc[commodities, matched])
            buyer_use = buyer_use - imported_use
        # Published make tables include signed scrap/rest-of-world entries. Allocate
        # ordinary domestic commodities only. Gross output above retains all sales.
        ordinary = [code for code in commodities if code not in ('Used', 'Other')]
        make_groups = production.loc[matched, ordinary].groupby(BEA_GROUPS).sum()
        use_groups = buyer_use.loc[ordinary].T.groupby(BEA_GROUPS).sum().T
        if (supply.loc[ordinary] <= 0).any():
            raise ValueError(f'Invalid U.S. domestic commodity supply in {year}')
        flows = make_groups.div(supply.loc[ordinary], axis=1) @ use_groups
        # When the published import-use estimate exceeds total use, a buyer
        # can have a negative net purchase. Preserve that supplier's measured
        # total internal sales and allocate them across buyers with positive use.
        negative_rows = flows.lt(0).any(axis=1)
        if negative_rows.any():
            original = flows.loc[negative_rows]
            net_sales = original.sum(axis=1)
            if (net_sales < 0).any():
                raise ValueError(f'Negative total domestic intermediate sales in {year}')
            positive = original.clip(lower=0)
            flows.loc[negative_rows] = positive.mul(net_sales / positive.sum(axis=1), axis=0)
            np.testing.assert_allclose(flows.loc[negative_rows].sum(axis=1), net_sales)
            print(f'{year}: reconciled signed bilateral purchases '
                  f'({-original.clip(upper=0).sum().sum():.2f} million dollars)')
        factor_cost = panel.loc[panel.year == year].set_index('naics')[['capital_cost', 'labor_cost']]
        factor_cost.columns = ['capital', 'labor']
        assert set(output.index) == set(factor_cost.index) == {row[0] for row in CROSSWALK}
        yield year, flows, output, factor_cost


def us_network(data_dir, panel, scopes):
    rows = []
    for year, flows, output, factor_cost in us_network_matrices(data_dir, panel):
        row = {'year': year}
        for suffix, excluded in scopes.items():
            selected = sorted(set(output.index) - excluded)
            weights = network_weights(flows, output, factor_cost, selected)
            for f, col in [('capital', 'k'), ('labor', 'l')]:
                row[f'lambda_{col}{suffix}'] = weights[f]
        rows.append(row)
    return pd.DataFrame(rows).set_index('year').rolling(2).mean().reset_index()
