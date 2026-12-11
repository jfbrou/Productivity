"""Check the equipment TFP contrast against independently surveyed capacity utilization."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from international_growth_data import OUT, TEN, modern_sources
from international_growth_patterns import EARLY, LATE, EQUIPMENT
from international_industries import ISO
from international_comparison import NAMES

DIVISIONS = {g:range(int(g[1:3]),int(g[-2:])+1) for g in TEN}


def annual_rates(path):
    with ZipFile(path) as z:
        w=load_workbook(BytesIO(z.read('industry_subsectors_nsa_q_nace2.xlsx')),read_only=True,data_only=True)
    assert any('current level of capacity utilization' in str(v).lower() for row in w['Index'].values for v in row)
    records=[]
    for branch,codes in DIVISIONS.items():
        for code in codes:
            it=w[str(code)].values
            columns=next(it)
            selected={j:ISO[k.split('.')[1]] for j,k in enumerate(columns) if isinstance(k,str) and
                      k.endswith('.13.QP.Q') and k.split('.')[1] in ISO}
            for row in it:
                date=str(row[0])
                if not date[:4].isdigit() or not 1996<=int(date[:4])<=2019: continue
                for j,c in selected.items():
                    v=row[j]
                    if isinstance(v,(int,float)) and 0<v<=100:
                        records.append((branch,code,c,int(date[:4]),date,float(v)))
    raw=pd.DataFrame(records,columns=['industry','division','country','year','quarter','rate'])
    assert not raw.duplicated(['division','country','quarter']).any()
    g=raw.groupby(['industry','country','year','division']).rate.agg(['count','mean']).query('count==4')
    g=g.groupby(['industry','country','year'])['mean'].agg(['size','mean']).reset_index()
    g=g[g['size']==g.industry.map({k:len(v) for k,v in DIVISIONS.items()})]
    return g.rename(columns={'mean':'rate'})[['country','industry','year','rate']]


def capital_shares(modern,countries):
    rows=[]
    for c in countries:
        raw,alternatives=modern[c]
        d=raw[raw.year.between(1995,2019)].copy()
        valid=(np.isfinite(d[NAMES]) & d[NAMES].gt(0)).all(axis=1)
        ok=set(d[valid].groupby('source').size().loc[lambda v:v==25].index)
        for branch in TEN:
            group=next(x for x in alternatives[branch] if x and set(x)<=ok)
            sums=d[d.source.isin(group)].groupby('year')[['capital_cost','labor_cost']].sum()
            share=sums.capital_cost/sums.sum(axis=1)
            rows.append(((share+share.shift())/2).rename('capital_share').reset_index().assign(country=c,industry=branch))
    return pd.concat(rows,ignore_index=True)


def run(out):
    panel=pd.read_csv(out/'annual.csv.gz').query('sample=="manufacturing"')
    rates=annual_rates(out/'ecfin_industry.zip')
    countries=set(rates.country)&set(panel.country)
    shares=capital_shares(modern_sources(),countries)
    z=panel.merge(shares,on=['country','industry','year'],validate='one_to_one').merge(rates,on=['country','industry','year'],validate='one_to_one')
    z=z.sort_values(['country','industry','year'])
    by=z.groupby(['country','industry'])
    z['util_growth']=100*np.log(z.rate).groupby([z.country,z.industry]).diff().where(by.year.diff()==1)
    z['capital_adjusted']=z.tfp-z.capital_share*z.util_growth
    z['unit_adjusted']=z.tfp-z.util_growth
    z['equipment']=z.industry.isin(EQUIPMENT)
    summary=[]
    for name,a,b in [('main',EARLY,LATE),('pre_crisis',(2005,2007),LATE)]:
        blocks=[]
        for span in [a,b]:
            g=z[z.year.between(*span)].dropna(subset=['util_growth']).groupby(['country','industry','equipment'])
            v=g[['tfp','capital_adjusted','unit_adjusted','util_growth']].mean()
            blocks.append(v[g.size()==span[1]-span[0]+1])
        diff=(blocks[0]-blocks[1]).dropna().reset_index()
        # Keep both sides of the comparison in each country and at least two branches on each side.
        count=diff.groupby(['country','equipment']).size().unstack(fill_value=0)
        keep=count[(count>=2).all(axis=1)].index
        summary.append(diff[diff.country.isin(keep)].assign(window=name))
    pd.concat(summary,ignore_index=True).to_csv(out/'capacity_checks.csv',index=False)
    z.to_csv(out/'capacity_matched.csv.gz',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
