"""Assemble matched supplier accounts, innovation measures and independent industry surveys."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from international_capacity import DIVISIONS
from international_comparison import INPUT, NAMES
from international_detail_data import INPUTS, ISO, modern_sources
from international_growth_data import OUT as PREVIOUS, TEN
from us_comparison import aggregate_quantities, group_midpoint, VOLUMES

OUT = PREVIOUS.parent / 'equipment_mechanisms'
KEY = ['country','industry']
INDEX = [*KEY,'year']
EXTRA = {'GO_CP':'gross_output','GO_Q':'real_gross_output','II_CP':'intermediate_cost','II_Q':'intermediates'}


def production():
    """Construct a common domestic gross-output primal and dual accounting on the original groups."""
    panel = pd.read_csv(PREVIOUS/'annual.csv.gz')
    measured = panel.query('sample=="go_manufacturing"').set_index(INDEX)
    national = pd.read_csv(INPUTS/'intanprod_national.csv.gz', usecols=['geo_code','nace_r2_code','year',*EXTRA]).rename(
        columns={'nace_r2_code':'source',**EXTRA})
    national['country'] = national.geo_code.map(ISO)
    rows=[]
    for c,(d,choices) in modern_sources().items():
        if c not in measured.index.get_level_values('country'): continue
        if c not in ['USA','CAN']:
            d=d.merge(national[national.country.eq(c)],on=['source','year'],validate='one_to_one')
        d=d[d.year.between(1995,2019)].sort_values(['source','year']).copy()
        fields=NAMES+list(EXTRA.values())
        complete=(np.isfinite(d[fields]) & d[fields].gt(0)).all(axis=1)
        ok=set(d[complete].groupby('source').size().loc[lambda x:x==25].index)
        mapping={}
        for group in TEN:
            members=next(m for m in choices[group] if m and set(m)<=ok)
            mapping.update(dict.fromkeys(members,group))
        d=d[d.source.isin(mapping)].copy()
        d['group']=d.source.map(mapping)
        p=aggregate_quantities(d,'source',VOLUMES)
        cost=p.capital_cost+p.labor_cost+p.intermediate_cost
        g=pd.DataFrame({'go':100*p.real_gross_output_growth,'tfp':100*p.tfp_growth,
                        'price':100*np.log(p.gross_output).groupby(level='group').diff()-100*p.real_gross_output_growth})
        for factor,bill in [('capital','capital_cost'),('labor','labor_cost'),('intermediates','intermediate_cost')]:
            share=group_midpoint(p[bill]/cost)
            gr=100*p[factor+'_growth']
            pg=100*np.log(p[bill]).groupby(level='group').diff()-gr
            g[factor+'_growth']=gr
            g[factor+'_quantity_contribution']=share*gr
            g[factor+'_price_contribution']=share*pg
        g['go_tfp']=g.go-g.filter(like='_quantity_contribution').sum(axis=1)
        g['wedge_growth']=100*np.log(p.gross_output/cost).groupby(level='group').diff()
        g['chain_remainder']=g.price-g.filter(like='_price_contribution').sum(axis=1)+g.go_tfp-g.wedge_growth
        rows.append(g.dropna().rename_axis(['industry','year']).reset_index().assign(country=c))
    g=pd.concat(rows).set_index(INDEX).sort_index()
    for ours,theirs in [('go_tfp','go_tfp'),('go','real_output'),('price','price_growth'),('tfp','tfp')]:
        pd.testing.assert_index_equal(g.index,measured.sort_index().index)
        np.testing.assert_allclose(g[ours],measured.sort_index()[theirs],atol=1e-8)
    return g.reset_index()


def innovation(out):
    """Read published branch aggregates. Keep spending and real stock growth as distinct measures."""
    ids=['geo_code','nace_r2_code','year']
    wanted=['I_RD','I_GFCF','Iq_RD','Iq_GFCF','Kq_RD','Kq_GFCF','Kq_Soft_DB','Kq_OMach']
    d=pd.read_csv(out/'capital.csv.gz', usecols=ids+wanted)
    d=d[d.nace_r2_code.isin(TEN)].copy()
    va=pd.read_csv(INPUTS/'intanprod_national.csv.gz',usecols=ids+['VA_CP'])
    d=d.merge(va,on=ids,validate='one_to_one')
    d['rd_va']=100*d.I_RD/d.VA_CP.where(d.VA_CP>0)
    d['investment_va']=100*d.I_GFCF/d.VA_CP.where(d.VA_CP>0)
    d=d.sort_values(ids)
    for k in wanted[2:]:
        logs=np.log(d[k].where(d[k]>0))
        d[k+'_g']=100*logs.groupby([d.geo_code,d.nace_r2_code]).diff().where(d.groupby(ids[:2]).year.diff()==1)
    def productivity(file,which):
        cols=['VAConTFP','VAConTangICT','VAConTangNICT','VAConIntang','VAConH','VAConLC']
        total='VAadj_G' if which=='extended' else 'VA_G'
        parts=[]
        for v in pd.read_csv(file,usecols=ids+['var','value'],chunksize=300000):
            parts.append(v[v.nace_r2_code.isin(TEN)&v['var'].isin(cols+[total])])
        f=pd.concat(parts).pivot(index=ids,columns='var',values='value')
        ok=(f[total]-f[cols].sum(axis=1,min_count=len(cols))).abs()<=.002
        return f.VAConTFP.where(ok).rename(which)
    d=d.merge(pd.concat([productivity(out/'extended.csv.gz','extended'),productivity(INPUT/'productivity-klems-basic.csv.gz','basic')],axis=1),
              on=ids,how='outer',validate='one_to_one')
    d['country']=d.geo_code.map(ISO)
    return d.rename(columns={'nace_r2_code':'industry'}).dropna(subset='country')


def euro_series(path):
    raw=json.loads(path.read_text())
    labels={d:{v:k for k,v in raw['dimension'][d]['category']['index'].items()} for d in raw['id']}
    records=[]
    for key,value in raw['value'].items():
        v={d:labels[d][idx] for d,idx in zip(raw['id'],np.unravel_index(int(key),raw['size']),strict=True)}
        if v['geo'] not in ISO: continue
        records.append((ISO[v['geo']],v['nace_r2'],int(v['time']),value,raw.get('status',{}).get(key,'')))
    return pd.DataFrame(records,columns=['country','code','year','value','flag'])


def euro_branches(path,variable):
    z=euro_series(path)
    assert not z.duplicated(['country','year','code']).any()
    pivot=z.pivot(index=['country','year'],columns='code',values='value').sort_index()
    # Real BERD is additive in constant PPS; for STS division indices use mean log growth.
    # Use the same published group or the same complete constituent set in every year.
    frames=[]
    for branch,divs in DIVISIONS.items():
        fields=['C'+str(k) for k in divs]
        for c,x in pivot.groupby('country'):
            x=x.droplevel('country')
            full=x.reindex(range(1995,2020))
            candidates=[]
            if branch in x: candidates.append((full[branch],'published'))
            if set(fields)<=set(x.columns):
                vals=full[fields]
                agg=vals.sum(axis=1,min_count=len(fields)) if variable=='berd' else np.exp(np.log(vals.where(vals>0)).mean(axis=1,skipna=False))
                candidates.append((agg,'divisions'))
            if not candidates: continue
            series,mode=max(candidates,key=lambda s:s[0].notna().sum())
            gr=100*np.log(series.where(series>0)).diff()
            frames.append(pd.DataFrame({variable:gr,variable+'_source':mode,variable+'_level':series},index=series.index).rename_axis('year').reset_index()
                          .assign(country=c,industry=branch))
    return pd.concat(frames,ignore_index=True)


def survey(file):
    rows=[]
    with ZipFile(file) as archive:
        files=[('industry_subsectors_nsa_q8_nace2.xlsx',
                {'8.F2':'demand_limit','8.F6':'finance_limit','8.F3':'labor_limit','8.F4':'material_limit'},4),
               ('industry_subsectors_nsa_m_nace2.xlsx',{'2.B':'orders','3.B':'export_orders','4.B':'inventories'},12)]
        for name,questions,nperiods in files:
            wb=load_workbook(BytesIO(archive.read(name)),read_only=True,data_only=True)
            for branch,codes in DIVISIONS.items():
                division_years=[]
                for division in codes:
                    it=wb[str(division)].values
                    labels=next(it)
                    columns=[]
                    for j,lab in enumerate(labels[1:],1):
                        if not isinstance(lab,str): continue
                        _,geo,code,q,ans,freq=lab.split('.')
                        item=questions.get(q+'.'+ans)
                        if geo in ISO and item:
                            assert int(code)==division
                            columns.append((j,ISO[geo],item))
                    records=[]
                    for row in it:
                        date=str(row[0])
                        if not date[:4].isdigit() or not 1995<=int(date[:4])<=2019: continue
                        for j,c,var in columns:
                            val=row[j]
                            if isinstance(val,(int,float)) and (-100 if nperiods==12 else 0)<=val<=100:
                                records.append((int(date[:4]),c,var,date,val))
                    r=pd.DataFrame(records,columns=['year','country','item','date','v'])
                    assert not r.duplicated(['date','country','item']).any()
                    g=r.groupby(['year','country','item']).v.agg(['size','mean'])
                    division_years.append(g['mean'].where(g['size']==nperiods).rename(division))
                v=pd.concat(division_years,axis=1).mean(axis=1,skipna=False).dropna().unstack('item')
                rows.append(v.reset_index().assign(industry=branch))
    # Quarterly and monthly questions occupy disjoint columns.
    return pd.concat(rows).groupby(INDEX,as_index=False).first()


def build(out):
    base=pd.read_csv(PREVIOUS/'annual.csv.gz').query('sample=="manufacturing"')[INDEX+['tfp','real_output']].rename(columns={'real_output':'va_growth'})
    g=production().rename(columns={'tfp':'go_sample_va_tfp'})
    base=base.merge(g,on=INDEX,how='left',validate='one_to_one')
    for features in [innovation(out),survey(PREVIOUS/'ecfin_industry.zip'),
                     euro_branches(out/'berd.json','berd'),euro_branches(out/'sts_inpr_a.json','industrial_output'),
                     euro_branches(out/'sts_inpp_a.json','producer_prices')]:
        base=base.merge(features,on=INDEX,how='left',validate='one_to_one')
    return base.sort_values(INDEX)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    build(args.output).to_csv(args.output/'annual_evidence.csv.gz',index=False)
