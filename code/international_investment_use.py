"""Trace industry sales to domestic and foreign fixed investment in OECD ICIO."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import solve

from extract_oecd_icio import read_matrix
from international_growth_data import OUT
from international_mechanisms import industry_map
from international_trade_exposures import ROOT


def exposures(archives, labels, year):
    axes = [pd.read_excel(labels,sh,header=2,nrows=4250) for sh in ['RowItems','ColItems']]
    pd.testing.assert_series_equal(axes[0]['Sector code'],axes[1]['Sector code'])
    lab = axes[0].rename(columns={'Country':'country','Industry / Final demand':'product'})
    canon = {'CN1':'CHN','CN2':'CHN','MX1':'MEX','MX2':'MEX'}
    origin = lab.country.replace(canon).to_numpy()
    assert len(set(origin)) == 81
    fd = pd.read_excel(labels,'ColItems',header=2).iloc[4250:4250+81*6]
    np.testing.assert_array_equal(fd['Industry / Final demand'],np.tile(['HFCE','NPISH','GGFC','GFCF','INVNT','DPABR'],81))
    dest = fd.Country.to_numpy()[::6]
    np.testing.assert_array_equal(fd.Country,np.repeat(dest,6))
    name = f'icio_2025_tiva{year%100:02}.mmat.zip'
    with ZipFile(ROOT/'data/oecd_icio_2025/blocks.zip') as ref, (archives/name).open('rb') as src:
        hashes = dict(line.split()[::-1] for line in ref.read('source_sha256.txt').decode().splitlines())
        assert hashlib.file_digest(src,'sha256').hexdigest() == hashes[name]
    m = read_matrix(archives/name,year)
    z = m[:,:4250]
    f = m[:,4250:].reshape(4250,85,6)
    assert not f[:,81:,:].any()
    gfcf = f[:,:81,3]
    households = f[:,:81,0]
    output = m.sum(axis=1)
    active = output>0
    assert np.max(np.abs(m[~active])) < 1e-7 and np.max(np.abs(z[:,~active])) < 1e-7
    # Each supplier sends a share of its output to buyers who in turn serve final demand.
    matrix = np.eye(sum(active)) - z[np.ix_(active,active)]/output[active,None]
    basket = {'investment':gfcf, 'households':households,
              'machinery':gfcf*lab['product'].isin(['C26','C27','C28','C29','C301','C302T309']).to_numpy()[:,None],
              'construction':gfcf*lab['product'].eq('F').to_numpy()[:,None],
              'transport_equipment':gfcf*lab['product'].isin(['C29','C301','C302T309']).to_numpy()[:,None]}
    rhs = np.column_stack([*(u[active] for u in basket.values()),f[active].sum(axis=(1,2))])/output[active,None]
    fractions = solve(matrix,rhs)
    np.testing.assert_allclose(fractions[:,-1],1,rtol=1e-8)
    np.testing.assert_allclose(matrix @ fractions, rhs, atol=1e-10)
    embodied = fractions[:,:81]*output[active,None]
    domestic = dest[None,:]==origin[active,None]
    rows = pd.DataFrame({'country':origin[active],'product':lab.loc[active,'product'].values,
                         'output':output[active], 'primary_share':output[active]-z[:,active].sum(axis=0),
                         'direct_investment':gfcf[active].sum(axis=1),
                         'domestic_embodied':(embodied*domestic).sum(axis=1),
                         'foreign_embodied':(embodied*(~domestic)).sum(axis=1)})
    frames = []
    for sample, label in [('manufacturing','manufacturing10'),('market','market11')]:
        rows['industry'] = rows['product'].map(industry_map(label,rows['product'].unique()))
        g=rows.dropna(subset='industry').groupby(['country','industry']).sum(numeric_only=True)
        for k in ['primary_share','direct_investment','domestic_embodied','foreign_embodied']:
            g[k] = g[k]/g.output
        g['total_embodied']=g.domestic_embodied+g.foreign_embodied
        frames.append(g.reset_index().assign(sample=sample,year=year))
    weights = []
    for j,(use,final_use) in enumerate(basket.items()):
        requirements = fractions[:,j*81:(j+1)*81]*output[active,None]
        assert (final_use.sum(axis=0)>0).all()
        # A dollar spent by each destination induces both direct and indirect gross production.
        w = pd.DataFrame(requirements/final_use.sum(axis=0),columns=dest)
        w['country'] = origin[active]
        for sample, label in [('manufacturing','manufacturing10'),('market','market11')]:
            w['industry'] = lab.loc[active,'product'].map(industry_map(label,lab['product'].unique())).to_numpy()
            a = w.groupby(['country','industry'])[dest].sum()
            weights.append(a.rename_axis(columns='destination').stack().rename('domar').reset_index()
                           .assign(sample=sample,use=use,year=year))
    spending=pd.DataFrame({k:v.sum(axis=0) for k,v in basket.items()},index=dest)
    return (pd.concat(frames,ignore_index=True),pd.concat(weights,ignore_index=True),
            spending.rename_axis('destination').reset_index().assign(year=year))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    results = [exposures(args.archives,args.labels,y) for y in [1995,2000]]
    for j,name in enumerate(['investment_use','final_demand_weights','initial_spending']):
        pd.concat([r[j] for r in results],ignore_index=True).to_csv(args.output/f'{name}.csv.gz',index=False)
