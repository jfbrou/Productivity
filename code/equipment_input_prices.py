"""Trace intermediate-price changes using fixed bilateral OECD supplier baskets."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from equipment_mechanisms_data import INPUT, INPUTS, ISO, KEY, OUT, PREVIOUS
from equipment_mechanisms import EARLY, LATE, PRE, group_sample, gap_by_country
from extract_oecd_icio import read_matrix
from international_comparison import exchange_rates
from international_mechanisms import industry_map, fit, validate
from international_trade_exposures import ROOT


def products(code,manufacturing):
    # Prefer product detail; use coarser nonmanufacturing price series where needed.
    section=code[0]
    special={'J58T60':'J58-J60','J62_63':'J62-J63','C24A':'C24-C25','C24B':'C24-C25'}
    primary=special.get(code,code)
    if section=='C': return list(dict.fromkeys([primary,manufacturing.get(code,code)]))
    pooled={'D':'D-E','E':'D-E','J':'J+M+N','M':'J+M+N','N':'J+M+N','K':'K+L','L':'K+L','R':'R-S','S':'R-S'}
    return list(dict.fromkeys([primary,section,*(['M-N'] if section in ['M','N'] else []),pooled.get(section,section)]))


def weights(archives,labels,year,buyers):
    axes=[pd.read_excel(labels,sheet,header=2,nrows=4250) for sheet in ['RowItems','ColItems']]
    pd.testing.assert_series_equal(axes[0]['Sector code'],axes[1]['Sector code'])
    lab=axes[0]
    code=lab['Industry / Final demand']
    origin=lab.Country.replace({'CN1':'CHN','CN2':'CHN','MX1':'MEX','MX2':'MEX'})
    mfg=industry_map('manufacturing10',code.unique())
    name=f'icio_2025_tiva{year%100:02}.mmat.zip'
    with ZipFile(ROOT/'data/oecd_icio_2025/blocks.zip') as ref,(archives/name).open('rb') as data:
        match=dict(line.split()[::-1] for line in ref.read('source_sha256.txt').decode().splitlines())
        assert hashlib.file_digest(data,'sha256').hexdigest()==match[name]
    z=read_matrix(archives/name,year)[:,:4250]
    records=[]
    for c,b in buyers:
        v=z[:,(origin.eq(c)&code.map(mfg).eq(b)).to_numpy()].sum(axis=1)
        assert v.sum()>0 and v.min()>=0
        s=pd.DataFrame({'supplier':origin,'product':code,'weight':v/v.sum()}).groupby(['supplier','product']).sum().reset_index()
        records.append(s[s.weight>0].assign(country=c,industry=b))
    result=pd.concat(records,ignore_index=True)
    np.testing.assert_allclose(result.groupby(KEY).weight.sum(),1)
    return result


def supplier_prices(out):
    raw=pd.read_csv(INPUTS/'intanprod_national.csv.gz',usecols=['geo_code','nace_r2_code','year','GO_PI'])
    raw['supplier']=raw.geo_code.map(ISO)
    raw=raw[raw.supplier.notna()&raw.year.between(1995,2019)].sort_values(['supplier','nace_r2_code','year']).copy()
    raw['growth']=100*np.log(raw.GO_PI.where(raw.GO_PI>0)).groupby([raw.supplier,raw.nace_r2_code]).diff()
    price=raw.pivot(index=['supplier','nace_r2_code'],columns='year',values='growth').loc[:,1996:2019].dropna()
    annual=pd.read_csv(PREVIOUS/'annual.csv.gz')
    own=annual[annual['sample'].isin(['go_market','go_manufacturing']) & annual.country.isin(['CAN','USA'])]
    na=own.pivot(index=KEY,columns='year',values='price_growth')
    na.index.names=price.index.names
    price=pd.concat([na,price[~price.index.isin(na.index)]])
    fx=exchange_rates(INPUT/'productivity-wdi-peers.json')
    meta,rows=json.loads((out/'canadian_fx.json').read_text())
    assert all(v['indicator']['id']=='PA.NUS.FCRF' and v['countryiso3code']=='CAN' for v in rows)
    fx['CAN']=pd.Series({int(r['date']):r['value'] for r in rows})
    return price,100*np.log(fx).diff()


def run(out,archives,labels):
    evidence=pd.read_csv(out/'annual_evidence.csv.gz')
    sh=pd.read_csv(PREVIOUS/'annual.csv.gz').query('sample=="go_manufacturing"')[KEY+['year','input_share']]
    evidence=evidence.merge(sh,on=KEY+['year'],validate='one_to_one')
    evidence['observed_input_inflation']=evidence.intermediates_price_contribution/evidence.input_share
    buyers=evidence.groupby(KEY).size().index
    price,fx=supplier_prices(out)
    all_rows=[]
    for vintage in [1995,2000]:
        w=weights(archives,labels,vintage,buyers)
        mapping=industry_map('manufacturing10',w['product'].unique())
        available=set(price.index)
        selected={(s,p):next((g for g in products(p,mapping) if (s,g) in available),None)
                  for s,p in w[['supplier','product']].drop_duplicates().itertuples(index=False,name=None)}
        w['series']=[selected[k] for k in zip(w.supplier,w['product'])]
        w=w.dropna(subset='series').copy()
        w['category']=np.select([w['product'].map(mapping).isin(['C26-C27','C28','C29-C30']),
                                 w['product'].str.startswith('C')&w['product'].ne('C19'),
                                 w['product'].str[0].isin(['B','D','E'])|w['product'].eq('C19')],
                                ['equipment_supplier','other_manufacturing','mining_energy_utilities'],default='remaining')
        for label,a,b in [('quieter_windows',EARLY,LATE),('precrisis',PRE,LATE),('crisis_signal',PRE,(2008,2011))]:
            # Accelerations in local-currency price inflation. Convert each bilateral leg into buyer currency.
            inflation=price.loc[:,slice(*b)].mean(axis=1)-price.loc[:,slice(*a)].mean(axis=1)
            currency=fx.loc[slice(*b)].mean()-fx.loc[slice(*a)].mean()
            source=w.set_index(['supplier','series']).index.map(inflation)
            assert np.isfinite(source).all()
            z=w.copy()
            z['local']=z.weight*source
            z['exchange']=z.weight*(z.country.map(currency)-z.supplier.map(currency))
            assert np.isfinite(z.exchange).all()
            z['contribution']=z.local+z.exchange
            z['foreign']=z.contribution.where(z.country!=z.supplier,0)
            self_input=z.country.eq(z.supplier)&z['product'].map(mapping).eq(z.industry)
            z['other_sources']=z.contribution.where(~self_input,0)
            g=z.groupby(KEY)[['weight','contribution','local','exchange','foreign','other_sources']].sum()
            g=g.join(z.pivot_table(index=KEY,columns='category',values='contribution',aggfunc='sum',fill_value=0))
            g['normalized']=g.contribution/g.weight
            for k in ['observed_input_inflation','intermediates_price_contribution','tfp','go_tfp']:
                v=evidence.groupby(KEY+['year'])[k].first().unstack('year')
                g[k]=v.loc[:,slice(*b)].mean(axis=1)-v.loc[:,slice(*a)].mean(axis=1)
                if k in ['tfp','go_tfp']:
                    g[k+'_later_slowdown']=v.loc[:,slice(*EARLY)].mean(axis=1)-v.loc[:,slice(*LATE)].mean(axis=1)
            all_rows.append(g.reset_index().assign(vintage=vintage,period=label))
    cells=pd.concat(all_rows)
    cells.to_csv(out/'upstream_cells.csv',index=False)
    contrasts=[];models=[]
    columns=['weight','observed_input_inflation','contribution','normalized','local','exchange','foreign','other_sources',
             'equipment_supplier','other_manufacturing','mining_energy_utilities','remaining']
    for (yr,era),d in cells.groupby(['vintage','period']):
        for case in ['all','without electrical','without US and UK']:
            eligible=group_sample(d,case)
            gap=gap_by_country(eligible,columns).mean()
            contrasts.append(dict(vintage=yr,period=era,case=case,**gap,mean_coverage=eligible.weight.mean()))
        for x in ['contribution','normalized','other_sources','foreign']:
            for response in ['observed_input_inflation','tfp_later_slowdown','go_tfp_later_slowdown']:
                for model in fit(d,response,[x]):
                    models.append(dict(vintage=yr,period=era,**model,heldout_mse_gain=validate(d,response,[x])['heldout_mse_gain']))
    pd.DataFrame(contrasts).to_csv(out/'upstream_contrasts.csv',index=False)
    pd.DataFrame(models).to_csv(out/'upstream_predictions.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    run(args.output,args.archives,args.labels)
