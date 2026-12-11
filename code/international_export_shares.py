"""Construct annual nominal manufacturing market shares from the 2025 OECD ICIO tables."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from extract_oecd_icio import LABELS, SOURCE, read_matrix
from international_growth_data import OUT
from international_mechanisms import industry_map
from international_trade_exposures import ROOT


def extract(archives, labels, countries):
    rows = pd.read_excel(labels, 'RowItems', header=2, nrows=4250)
    cols = pd.read_excel(labels, 'ColItems', header=2)
    pd.testing.assert_series_equal(rows['Sector code'], cols['Sector code'].iloc[:4250])
    origins = rows.Country.to_numpy()[::50]
    products = rows['Industry / Final demand'].to_numpy()[:50]
    np.testing.assert_array_equal(rows.Country, np.repeat(origins, 50))
    np.testing.assert_array_equal(rows['Industry / Final demand'], np.tile(products, 85))
    np.testing.assert_array_equal(cols.Country.iloc[4250:4250+81*6], np.repeat(origins[:81], 6))
    canon = pd.Index([{'CN1':'CHN', 'CN2':'CHN', 'MX1':'MEX', 'MX2':'MEX'}.get(c,c) for c in origins])
    mapping = industry_map('manufacturing10', products)
    industries = sorted(set(mapping.values()))
    grouped = pd.MultiIndex.from_product([canon, industries], names=['country','industry'])
    third = sorted(set(canon) - set(countries) - {'ROW'})
    out = []
    with ZipFile(ROOT/'data/oecd_icio_2025/blocks.zip') as ref:
        hashes = dict(line.split()[::-1] for line in ref.read('source_sha256.txt').decode().splitlines())
        for year in range(1995,2020):
            name = f'icio_2025_tiva{year%100:02}.mmat.zip'
            with (archives/name).open('rb') as src:
                assert hashlib.file_digest(src, 'sha256').hexdigest() == hashes[name]
            m = read_matrix(archives/name, year)
            final = m[:,4250:].reshape(85,50,85,6)
            assert not final[:,:,81:,:].any()
            sales = m[:,:4250].reshape(85,50,85,50).sum(axis=3) + final.sum(axis=3)
            np.testing.assert_allclose(sales.sum(axis=2), m.sum(axis=1).reshape(85,50), atol=1e-6)
            branch = np.stack([sales[:,[mapping.get(p)==i for p in products]].sum(axis=1)
                               for i in industries],axis=1)
            flows = pd.DataFrame(branch.reshape(-1,85),index=grouped,columns=canon)
            flows = flows.groupby(level=[0,1]).sum().T.groupby(level=0).sum().T
            imports = flows.copy()
            for seller in flows.columns:
                imports.loc[seller,seller] = 0.
            by_dest = imports.groupby(level='industry').sum()
            absorption = flows.groupby(level='industry').sum()
            if year == 1995:
                common = by_dest[third].div(by_dest[third].sum(axis=1),axis=0)
            for c in countries:
                own = flows.loc[c,c]
                sh = imports.loc[c,third]/by_dest[third]
                assert (sh>=0).all().all() and (sh<=1).all().all(), (year,c,sh.min().min(),sh.max().max(),sh.isna().sum().sum())
                # Arithmetic weighted mean of share levels avoids outsized effects of tiny flows.
                res = pd.DataFrame({'third_share':(sh*common).sum(axis=1),
                                    'export_share':imports.loc[c].sum(axis=1)/by_dest.sum(axis=1),
                                    'home_share':own/absorption[c], 'destinations':len(third),
                                    'world_export_fraction_in_basket':by_dest[third].sum(axis=1)/by_dest.sum(axis=1)})
                out.append(res.assign(country=c,year=year).reset_index())
    panel = pd.concat(out,ignore_index=True)
    assert panel[['third_share','export_share','home_share']].apply(lambda s:s.between(0,1,inclusive='neither').all()).all()
    return panel


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__,epilog=f'Matrices: {SOURCE} ; labels: {LABELS}')
    parser.add_argument('archives',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    panel=pd.read_csv(args.output/'annual.csv.gz')
    countries=sorted(panel.loc[panel['sample']=='manufacturing','country'].unique())
    extract(args.archives,args.labels,countries).to_csv(args.output/'markets.csv.gz',index=False)
