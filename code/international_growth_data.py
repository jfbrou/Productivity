"""Annual industry TFP panels for the international growth-distribution investigation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from international_detail_data import BROAD, MFG, INPUTS, ISO, EXTENSION, balanced, modern_sources, vintage_2019, historical_sources, OLD
from international_comparison import NAMES
from us_comparison import VOLUMES, aggregate_quantities, load_matched_panels, group_midpoint

OUT = EXTENSION/'results/growth_patterns'
TEN = [s for s in MFG if s!='C19']
SERVICES = ['G','H','I','J58-J60','J61','J62-J63','K','L','M-N','R-S']


def panel_records(panel):
    frames=[]
    for c,(g,w,_,*other) in panel.items():
        x=g.stack().rename('tfp').to_frame()
        x['weight']=w.iloc[0].reindex(x.index.get_level_values(1)).to_numpy()
        if other: x['real_output']=other[0].stack()
        frames.append(x.rename_axis(['year','industry']).reset_index().assign(country=c))
    return pd.concat(frames,ignore_index=True)


def production_accounts(modern):
    names={'GO_CP':'gross_output','GO_Q':'real_gross_output','II_CP':'intermediate_cost','II_Q':'intermediates'}
    national=pd.read_csv(INPUTS/'intanprod_national.csv.gz',
                         usecols=['geo_code','year','nace_r2_code',*names]).rename(columns=names)
    national['iso']=national.geo_code.map(ISO)
    extra=list(names.values())
    for c,(raw,opts) in modern.items():
        if c not in ['CAN','USA']:
            n=national[national.iso.eq(c)].rename(columns={'nace_r2_code':'source'})
            if n.empty: continue
            raw=raw.merge(n[['source','year',*extra]],on=['source','year'],validate='one_to_one')
        for label,groups in [('market',BROAD),('manufacturing',TEN),('services',SERVICES)]:
            d=raw[raw.year.between(1995,2019)].sort_values(['source','year']).copy()
            usable=(np.isfinite(d[NAMES+extra]) & d[NAMES+extra].gt(0)).all(axis=1)
            counts=d[usable].groupby('source').size()
            ok=set(counts[counts==25].index)
            mapping={}
            for g in groups:
                match=next((m for m in opts.get(g,[]) if m and set(m)<=ok),None)
                if match: mapping.update(dict.fromkeys(match,g))
            if set(mapping.values())!=set(groups): continue
            d=d[d.source.isin(mapping)].copy()
            d['group']=d.source.map(mapping)
            p=aggregate_quantities(d,'source',VOLUMES)
            costs=p.capital_cost+p.labor_cost+p.intermediate_cost
            shares=pd.DataFrame({k:group_midpoint(p[v]/costs) for k,v in [('capital','capital_cost'),('labor','labor_cost'),('intermediates','intermediate_cost')]})
            go=p.real_gross_output_growth-sum(shares[k]*p[k+'_growth'] for k in shares)
            # Convert GO residuals into per-unit-of-primary-factor units before comparing magnitudes.
            prod=pd.DataFrame({'tfp':100*p.tfp_growth,'go_tfp':100*go,
                               'scaled_go':100*go/(1-shares.intermediates),'input_share':shares.intermediates,
                               'real_output':100*p.real_gross_output_growth})
            prod['price_growth']=100*np.log(p.gross_output).groupby(level='group').diff()-prod.real_output
            prod['weight']=p.va/p.va.groupby(level='year').transform('sum')
            prod['weight']=prod.weight.groupby(level='group').transform('first')
            yield prod.dropna().rename_axis(['industry','year']).reset_index().assign(country=c,sample='go_'+label)


def build():
    modern=modern_sources()
    out=[]
    for label,groups in [('market',BROAD),('manufacturing',TEN),
                        ('services',SERVICES)]:
        p=balanced(modern,groups,1995,2019,label,with_output=True)
        out.append(panel_records(p).assign(sample=label))
    out.extend(production_accounts(modern))
    old=balanced(vintage_2019(),TEN,2000,2015,'archive',with_output=True)
    out.append(panel_records(old).assign(sample='archive'))
    old_groups = [g for g in OLD if g != 'woodpaper']
    codes = ['C10-C12','C13-C15','C20-C21','C22-C23','C24-C25','C28','C26-C27','C29-C30']
    archives = historical_sources()
    long = balanced(archives,old_groups,1985,2006,'long_archive')
    if long:
        old_panel = panel_records(long)
        old_panel['industry'] = old_panel.industry.map(dict(zip(old_groups,codes,strict=True)))
        out.append(old_panel.assign(sample='long_archive'))
    for c,(raw,options) in archives.items():
        if c not in ['CHN','RUS','IND','KOR']: continue
        source = {c:(raw,{new:options[old] for old,new in zip(old_groups,codes,strict=True)})}
        end = min(2019,raw.year.max())
        p = balanced(source,codes,1995,end,'historical')
        if p: out.append(panel_records(p).assign(sample='historical_'+c))
    for c,p in zip(['CAN','USA'],load_matched_panels(),strict=True):
        p=p.copy()
        p['weight']=p.va/p.groupby('year').va.transform('sum')
        p['weight']=p.groupby('naics').weight.transform('first')
        out.append(p.assign(tfp=100*p.tfp_growth,go_tfp=100*p.go_tfp_growth,
                    real_output=100*p.real_va_growth,country=c,sample='north35')
                   .rename(columns={'naics':'industry'}).loc[lambda d:d.year>1961,
                           ['country','industry','year','weight','tfp','go_tfp','real_output','sample']])
    annual=pd.concat(out,ignore_index=True)
    assert not annual.duplicated(['sample','country','industry','year']).any()
    for label,d in annual.groupby('sample'):
        assert d.groupby(['industry','country']).size().eq(d.year.nunique()).all()
        np.testing.assert_allclose(d.groupby(['year','country']).weight.sum(),1)
        print(label,d.country.nunique(),d.industry.nunique(),d.year.min(),d.year.max(),flush=True)
    return annual


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    dest=parser.parse_args().output
    dest.mkdir(exist_ok=True,parents=True)
    build().to_csv(dest/'annual.csv.gz',index=False)
