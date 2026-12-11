"""Validate equipment-producer slowdowns, supply-chain incidence, and European asset prices."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from international_growth_data import OUT
from international_growth_patterns import EARLY, LATE, EQUIPMENT, KEY, annual_matrix, growth_cells, wdi_deflators, wdi_logs
from international_industries import ISO


def supplier_checks(panel,out):
    groups=[]
    for sample in ['manufacturing','go_manufacturing','archive',*[s for s in panel['sample'].unique() if s.startswith('historical_')]]:
        d=panel[panel['sample']==sample]
        for measure in (['tfp','go_tfp','scaled_go'] if sample=='go_manufacturing' else ['tfp']):
            x=annual_matrix(d,measure)
            windows={'main':(EARLY,LATE),'early_2000s':(EARLY,(2005,2007)), 'with_crisis':(EARLY,(2005,2019)),
                     'break_2000':((1996,2000),(2001,2019)), 'archive_dates':((2001,2004),(2012,2015))}
            if sample=='archive': windows={'archive_dates':windows['archive_dates']}
            if sample.startswith('historical_'):
                windows={'own_end':(EARLY,(2012,int(d.year.max())))} if d.year.max()>=2012 else {}
            w=d.drop_duplicates(KEY).set_index(KEY).weight
            for period,(a,b) in windows.items():
                early=x.loc[slice(*a)].mean()
                late=x.loc[slice(*b)].mean()
                parts=pd.DataFrame({'early':early,'late':late,'w':w,'equal':1})
                for selection,cs in [('equipment',EQUIPMENT),('non_electronic',EQUIPMENT[1:])]:
                    z=parts.copy()
                    if selection=='non_electronic':
                        z=z[z.index.get_level_values('industry')!='C26-C27']
                    z['equipment']=z.index.get_level_values('industry').isin(cs)
                    for weight in ['equal','w']:
                        dest=z[['early','late']].mul(z[weight],axis=0).groupby(['country',z.equipment]).sum()
                        dest=dest.div(z.groupby(['country','equipment'])[weight].sum(),axis=0)
                        dest['slow']=dest.early-dest.late
                        groups.append(dest.reset_index().assign(sample=sample,measure=measure,window=period,
                                      group=selection,weight=weight,first=a[0],last=b[1]))
    pd.concat(groups,ignore_index=True).to_csv(out/'equipment_countries.csv',index=False)
    # Compare the chosen sectors with every other same-size assignment on the same data.
    d=panel[panel['sample']=='manufacturing']
    x=annual_matrix(d,'tfp')
    slow=(x.loc[slice(*EARLY)].mean()-x.loc[slice(*LATE)].mean()).groupby('industry').mean()
    triples=[]
    for codes in itertools.combinations(slow.index,3):
        use=slow.index.isin(codes)
        triples.append(('+'.join(codes),slow[use].mean()-slow[~use].mean()))
    pd.DataFrame(triples,columns=['group','difference']).sort_values('difference',ascending=False).to_csv(out/'equipment_rank.csv',index=False)
    # Resample calendar years together across all cells within each era, preserving common shocks.
    equip=x.columns.get_level_values('industry').isin(EQUIPMENT)
    gap=(x.loc[:,equip].mean(axis=1)-x.loc[:,~equip].mean(axis=1))
    rng=np.random.default_rng(20261207)
    draws=[]
    for block in [2,3,4]:
        regimes=[]
        for window in [EARLY,LATE]:
            h=gap.loc[slice(*window)].to_numpy()
            start=rng.integers(len(h),size=(4999,int(np.ceil(len(h)/block))))
            idx=(start[:,:,None]+np.arange(block))%len(h)
            regimes.append(h[idx.reshape(len(idx),-1)[:,:len(h)]].mean(axis=1))
        diff=regimes[0]-regimes[1]
        draws.append((block,gap.loc[slice(*EARLY)].mean()-gap.loc[slice(*LATE)].mean(),*np.quantile(diff,[.025,.975])))
    pd.DataFrame(draws,columns=['year_block','difference','low','high']).to_csv(out/'equipment_intervals.csv',index=False)
    history=panel[panel['sample']=='long_archive'].copy()
    history['equipment']=history.industry.isin(EQUIPMENT)
    history.groupby(['country','year','equipment']).tfp.mean().to_csv(out/'archived_equipment_history.csv')
    # Four NAICS equipment industries alongside other manufacturing, using separately published annual accounts.
    n=panel[(panel['sample']=='north35')&panel.industry.str.startswith('3')&(panel.industry!='324')].copy()
    n['equipment']=n.industry.isin(['333','334','335','336'])
    long=n.groupby(['country','year','equipment'])[['tfp','go_tfp']].mean().reset_index()
    long.to_csv(out/'north_america_equipment_history.csv',index=False)


def asset_account_growth(path,unit):
    raw=json.loads(path.read_text())
    assert raw['id']==['freq','unit','asset10','geo','time']
    assert list(raw['dimension']['unit']['category']['index'])==[unit]
    idx=[{j:k for k,j in raw['dimension'][d]['category']['index'].items()} for d in raw['id']]
    codes={**ISO,'IS':'ISL','NO':'NOR','CH':'CHE','BA':'BIH','ME':'MNE','MD':'MDA','MK':'MKD',
           'AL':'ALB','RS':'SRB','TR':'TUR','UA':'UKR','XK':'XKX'}
    records=[]
    for offset,value in raw['value'].items():
        _,_,asset,geo,year=[m[i] for m,i in zip(idx,np.unravel_index(int(offset),raw['size']),strict=True)]
        if geo in codes and asset in ['N11MG','N1131G','N11KG'] and value > -100:
            records.append((codes[geo],asset,int(year),100*np.log1p(value/100)))
    return pd.DataFrame(records,columns=['destination','asset','year','inflation']).pivot(index=['destination','asset'],columns='year',values='inflation')


def incidence(out):
    f=pd.read_csv(out/'footprints.csv')
    w=f.pivot(index=['destination','sample','window','year'],columns='use',values=['covered','contribution','foreign','no_electronics'])
    # Midpoint accounting separates the amount of measured manufacturing needed from its supplier mix.
    rows=[]
    for use,reference in [('investment','households'),('machinery','construction'),('transport_equipment','construction')]:
        a,b=w.xs(use,level='use',axis=1),w.xs(reference,level='use',axis=1)
        ga,gb=a.contribution/a.covered,b.contribution/b.covered
        scale=(a.covered-b.covered)*(ga+gb)/2
        mix=(ga-gb)*(a.covered+b.covered)/2
        delta=a.contribution-b.contribution
        np.testing.assert_allclose((scale+mix),delta,atol=1e-10)
        rows.append(pd.DataFrame({'scale':scale,'mix':mix,'gap':delta,'foreign_gap':a.foreign-b.foreign,
                                  'excluding_electrical':a.no_electronics-b.no_electronics}).reset_index().assign(basket=use))
    effects=pd.concat(rows,ignore_index=True)
    effects.to_csv(out/'basket_differences.csv',index=False)
    prices=asset_account_growth(out/'eurostat_asset_prices.json','PD_PCH_PRE_NAC')
    vals=[]
    for period,(a,b) in {'main':(EARLY,LATE),'pre2000':((1996,2000),LATE),'including_crisis':(EARLY,(2005,2019))}.items():
        observed=(prices.loc[:,slice(*b)].mean(axis=1,skipna=False)-prices.loc[:,slice(*a)].mean(axis=1,skipna=False)).unstack('asset')
        for asset,use in [('N11MG','machinery'),('N1131G','transport_equipment')]:
            r=effects[(effects.basket==use)&(effects.window==period)].copy()
            r['observed']=r.destination.map(observed[asset]-observed.N11KG)
            vals.append(r.dropna(subset='observed'))
    v=pd.concat(vals,ignore_index=True)
    v.to_csv(out/'asset_prices.csv',index=False)
    tests=[]
    for (s,b,y,window),g in v.groupby(['sample','basket','year','window']):
        for signal in ['gap','foreign_gap','mix']:
            jack=[pearsonr(h[signal],h.observed).statistic for c in g.destination for h in [g[g.destination!=c]]]
            tests.append(dict(sample=s,basket=b,year=y,window=window,signal=signal,n=len(g),
                              pearson=pearsonr(g[signal],g.observed).statistic,
                              spearman=spearmanr(g[signal],g.observed).statistic,loo_min=min(jack),loo_max=max(jack)))
    pd.DataFrame(tests).to_csv(out/'asset_price_checks.csv',index=False)


def volume_checks(out):
    z=pd.read_csv(out/'basket_differences.csv').query('sample=="manufacturing" and window=="main" and year==1995')
    real=wdi_logs(out/'wdi_prices.json')
    rel=100*(real['NE.GDI.FTOT.KN']-real['NE.CON.PRVT.KN']).groupby('destination').diff().unstack('year')
    euro=asset_account_growth(out/'eurostat_asset_volumes.json','CLV_PCH_PRE')
    def slowdown(data):
        return data.loc[:,slice(*EARLY)].mean(axis=1,skipna=False)-data.loc[:,slice(*LATE)].mean(axis=1,skipna=False)
    e=slowdown(euro).unstack('asset')
    rows=[]
    for label,values in [('investment',slowdown(rel)),('machinery',e.N11MG-e.N11KG),('transport_equipment',e.N1131G-e.N11KG)]:
        g=z[z.basket==label].copy()
        g['relative_volume_slowdown']=g.destination.map(values)
        rows.append(g.dropna(subset='relative_volume_slowdown'))
    pd.concat(rows,ignore_index=True).to_csv(out/'volume_validation.csv',index=False)


def expanded_suppliers(out):
    p=pd.read_csv(out/'annual.csv.gz')
    base=p[p['sample']=='go_manufacturing']
    modern=p[p['sample']=='manufacturing']
    other=p[p['sample'].isin(['historical_CHN','historical_RUS'])]
    va=growth_cells(pd.concat([modern,other]),'tfp',EARLY,(2012,2016))
    go=growth_cells(base,'go_tfp',EARLY,(2012,2016)).rename(columns={'slow':'observed'})
    costs=pd.read_csv(out/'investment_use.csv.gz').query('sample=="manufacturing" and year==1995')
    v=va.merge(costs[KEY+['primary_share']],on=KEY,validate='one_to_one').merge(go[KEY+['observed']],on=KEY,how='left')
    assert v.primary_share.between(0,1).all() and v.country.nunique()==13 and v.observed.count()==80
    v['converted']=v.slow*v.primary_share
    v.to_csv(out/'conversion_check.csv',index=False)
    w=pd.read_csv(out/'final_demand_weights.csv.gz').query('sample=="manufacturing" and year==1995 and destination!="ROW"')
    results=[]
    for label,tfp in [('observed8',v.observed),('proxy8',v.converted.where(v.observed.notna())),('expanded13',v.observed.fillna(v.converted))]:
        z=w.merge(v[KEY].assign(tfp=tfp),on=KEY,how='left')
        z['covered']=z.domar.where(z.tfp.notna(),0)
        z['contribution']=z.domar*z.tfp
        z['foreign']=z.contribution.where(z.country!=z.destination,0)
        z['china']=z.contribution.where(z.country=='CHN',0)
        g=z.groupby(['destination','use'])[['covered','domar','contribution','foreign','china']].sum()
        g['coverage']=g.covered/g.domar
        results.append(g.reset_index().assign(specification=label))
    results=pd.concat(results)
    results.to_csv(out/'expanded_incidence.csv',index=False)
    rel=wdi_deflators(out/'wdi_prices.json')
    wdi=rel.loc[:,2012:2016].mean(axis=1,skipna=False)-rel.loc[:,1997:2004].mean(axis=1,skipna=False)
    prices=asset_account_growth(out/'eurostat_asset_prices.json','PD_PCH_PRE_NAC')
    ep=(prices.loc[:,2012:2016].mean(axis=1,skipna=False)-prices.loc[:,1997:2004].mean(axis=1,skipna=False)).unstack()
    tests=[]
    for spec,z in results.groupby('specification'):
        g=z.pivot(index='destination',columns='use',values='contribution')
        for use,ref,real in [('investment','households',wdi),('machinery','construction',ep.N11MG-ep.N11KG)]:
            matched=pd.concat([(g[use]-g[ref]).rename('gap'),real.rename('prices')],axis=1,join='inner').dropna()
            tests.append(dict(sample=spec,basket=use,n=len(matched),pearson=matched.gap.corr(matched.prices),
                              spearman=matched.gap.corr(matched.prices,method='spearman')))
    pd.DataFrame(tests).to_csv(out/'expanded_prices.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    supplier_checks(pd.read_csv(args.output/'annual.csv.gz'),args.output)
    incidence(args.output)
    expanded_suppliers(args.output)
    volume_checks(args.output)
    panel=pd.read_csv(args.output/'annual.csv.gz')
    detail=[]
    both=set(panel.loc[panel['sample']=='services','country']) & set(panel.loc[panel['sample']=='manufacturing','country'])
    for sample in ['services','manufacturing']:
        p=panel[panel['sample']==sample]
        restrictions={'main':p,'common_countries':p[p.country.isin(both)]}
        if sample=='services':
            restrictions['exclude_telecom_IT_finance']=p[~p.industry.isin(['J61','J62-J63','K'])]
        for rule,data in restrictions.items():
            x=annual_matrix(data,'tfp')
            for window,a,b in [('main',EARLY,LATE),('full_post',EARLY,(2005,2019)),('pre2000',(1996,2000),LATE)]:
                for era,span in [('early',a),('late',b)]:
                    v=x.loc[slice(*span)]
                    country=pd.DataFrame({'sd':v.std(),'q90_q10':v.quantile(.9)-v.quantile(.1),
                                          'average':v.mean()}).groupby('country').mean().reset_index()
                    detail.append(country.assign(sample=sample,rule=rule,window=window,era=era))
    pd.concat(detail).to_csv(args.output/'volatility_checks.csv',index=False)
