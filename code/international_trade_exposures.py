"""Extract partner sales and Chinese import penetration from the project's original OECD ICIO vintage."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from extract_oecd_icio import read_matrix
from international_industries import network_mapping

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'data/additional_growth_accounts/results/industry_mechanisms'
ENDPOINTS = [1995,2000,2004,2007,2012,2019]


def extract(archives, labels, out):
    rows = pd.read_excel(labels,'RowItems',header=2,nrows=4250)
    cols = pd.read_excel(labels,'ColItems',header=2)
    pd.testing.assert_series_equal(rows['Sector code'],cols['Sector code'].iloc[:4250])
    raw_ids = rows.Country.to_numpy()[::50]
    prod = rows['Industry / Final demand'].to_numpy()[:50]
    assert len(set(raw_ids))==85 and len(set(prod))==50
    np.testing.assert_array_equal(rows.Country,np.repeat(raw_ids,50))
    np.testing.assert_array_equal(rows['Industry / Final demand'],np.tile(prod,85))
    fd = cols.iloc[4250:4250+81*6]
    np.testing.assert_array_equal(fd.Country,np.repeat(raw_ids[:81],6))
    np.testing.assert_array_equal(fd['Industry / Final demand'],np.tile(['HFCE','NPISH','GGFC','GFCF','INVNT','DPABR'],81))
    canon = pd.Index([{'CN1':'CHN','CN2':'CHN','MX1':'MEX','MX2':'MEX'}.get(c,c) for c in raw_ids])
    out.mkdir(parents=True,exist_ok=True)
    competition = []
    with ZipFile(ROOT/'data/oecd_icio_2025/blocks.zip') as ref:
        hashes = dict(line.split()[::-1] for line in ref.read('source_sha256.txt').decode().splitlines())
        for year in ENDPOINTS:
            path = archives/f'icio_2025_tiva{year%100:02}.mmat.zip'
            with path.open('rb') as src:
                assert hashlib.file_digest(src,'sha256').hexdigest()==hashes[path.name]
            m = read_matrix(path,year)
            z = m[:,:4250].reshape(85,50,85,50)
            final = m[:,4250:].reshape(85,50,85,6)
            assert np.all(final[:,:,81:,:]==0)
            # Collapse the split Chinese and Mexican industries on both sides, including final demand.
            destinations = z.sum(axis=3)+final.sum(axis=3)
            np.testing.assert_allclose(destinations.sum(axis=2),m.sum(axis=1).reshape(85,50),atol=1e-6)
            sales = pd.DataFrame(destinations.reshape(-1,85),
                        index=pd.MultiIndex.from_product([canon,prod],names=['country','product']),columns=canon)
            sales = sales.groupby(level=['country','product']).sum().T.groupby(level=0).sum().T
            sales.columns.name='destination'
            if year==1995:
                for c in ['CAN','USA']:
                    published = pd.read_csv(ref.open(f'{c}1995.csv'),index_col='supplier')
                    np.testing.assert_allclose(sales.loc[c].sum(axis=1).reindex(prod),published.output.reindex(prod),rtol=1e-9,atol=.001)
                sales.stack().rename('sales').to_csv(out/'sales_1995.csv.gz')
                buyer_groups = network_mapping(True)
                columns = pd.MultiIndex.from_arrays([np.repeat(canon,50),
                           np.tile([buyer_groups.get(p[0],'excluded') for p in prod],85)],
                           names=['destination','customer'])
                flows = pd.DataFrame(m[:,:4250],index=pd.MultiIndex.from_product([canon,prod],
                                     names=['country','product']),columns=columns)
                domestic_and_foreign = flows.groupby(level=[0,1]).sum().T.groupby(level=[0,1]).sum().T
                np.testing.assert_allclose(domestic_and_foreign.sum().sum(),z.sum(),rtol=1e-12)
                long = domestic_and_foreign.stack(['destination','customer'],future_stack=True).rename('sales')
                long[long.ne(0)].to_csv(out/'intermediate_1995.csv.gz')
            imports = sales.loc['CHN'].stack().rename('chinese_sales')
            absorption = sales.groupby(level='product').sum().stack().rename('all_sales')
            t = pd.concat([imports,absorption],axis=1).reset_index().rename(columns={'destination':'country'})
            competition.append(t[t.country.ne('CHN')].assign(year=year))
    pd.concat(competition,ignore_index=True).to_csv(out/'import_competition.csv.gz',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    extract(args.archives,args.labels,args.output)
