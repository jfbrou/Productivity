"""Matched durable-goods, geographic, and credit-exposure sensitivities."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from equipment_mechanisms_data import KEY, OUT, euro_series, euro_branches
from equipment_mechanisms import EARLY, LATE, PRE, EQUIPMENT, period, group_sample, gap_by_country
from international_mechanisms import fit, validate, industry_map


def durability(out,panel):
    rates=[]
    for dataset,var in [('sts_inpp_a','prices'),('sts_inpr_a','production')]:
        v=euro_series(out/(dataset+'_durability.json')).pivot(index=['country','code'],columns='year',values='value').sort_index(axis=1)
        assert np.all(np.diff(v.columns)==1)
        rates.append((100*np.log(v.where(v>0)).diff(axis=1)).stack().rename(var))
    data=pd.concat(rates,axis=1).reset_index().rename(columns={'code':'industry'})
    rows=[]
    for label,w in [('early',EARLY),('peak',PRE)]:
        rates0=period(data,['prices','production'],w)
        rates1=period(data,['prices','production'],LATE)
        diff=(rates1-rates0).dropna()
        for other in ['MIG_DCOG','MIG_NDCOG','MIG_ING']:
            z=(diff.xs('MIG_CAG',level='industry')-diff.xs(other,level='industry')).dropna().reset_index()
            rows.append(z.assign(comparator=other,period=label,tfp_sample=z.country.isin(panel.country)))
    pd.concat(rows).to_csv(out/'durable_goods_controls.csv',index=False)


def wild_country_pvalue(data,outcome,regressors):
    """Restricted wild-cluster sign-flip test on the first slope, enumerating all country signs."""
    z=data[KEY+[outcome,*regressors]].dropna().reset_index(drop=True)
    codes=pd.Categorical(z.country).codes
    fixed=pd.get_dummies(z[KEY],drop_first=True,dtype=float)
    nuisance=np.column_stack([np.ones(len(z)),fixed,z[regressors[1:]]])
    projection=np.eye(len(z))-nuisance@np.linalg.pinv(nuisance)
    x=projection@z[regressors[0]].to_numpy()
    y=projection@z[outcome].to_numpy()
    def statistic(response):
        b=x@response/(x@x)
        error=response-x*b
        scores=np.bincount(codes,weights=x*error)
        return abs(b)*(x@x)/np.linalg.norm(scores)
    observed=statistic(y)
    stats=[statistic(projection@(y*np.asarray(signs)[codes])) for signs in product([-1,1],repeat=codes.max()+1)]
    return np.mean(np.asarray(stats)>=observed-1e-10)


def credit(out,panel):
    cells=pd.read_csv(out/'crisis_cells.csv')
    pre=period(panel,['tfp'],(1997,2000))
    mid=period(panel,['tfp'],(2001,2004))
    cells=cells.merge((pre-mid).rename(columns={'tfp':'prior_slow'}),on=KEY)
    rows=[]
    for label,cohort in [('manufacturing',cells),('equipment',cells[cells.industry.isin(EQUIPMENT)])]:
        for sensitivity,df in [('full',cohort),('without UK',cohort[cohort.country!='GBR']),
                               ('without Czechia',cohort[cohort.country!='CZE']),
                               ('without UK and Czechia',cohort[~cohort.country.isin(['CZE','GBR'])])]:
            for y,cols in [('late',['pre_finance_limit']),('late',['pre_finance_limit','pre_demand_limit','pre_boom']),
                           ('prior_slow',['pre_finance_limit']),('rd_hit',['pre_finance_limit']),('capital_hit',['pre_finance_limit'])]:
                for r in fit(df,y,cols):
                    if r['term']!='pre_finance_limit': continue
                    rows.append(dict(sample=label,sensitivity=sensitivity,**r,wild_p=wild_country_pvalue(df,y,cols),heldout_mse_gain=validate(df,y,cols)['heldout_mse_gain']))
    pd.DataFrame(rows).to_csv(out/'credit_sensitivity.csv',index=False)


def research_spending(out,panel):
    levels=euro_branches(out/'berd.json','berd').pivot(index=KEY,columns='year',values='berd_level')
    klems=panel.pivot(index=KEY,columns='year',values='Iq_RD')
    rows=[]
    for a,b in [(2005,2008),(2008,2012),(2012,2016),(2008,2016),(2008,2019)]:
        frames=[]
        for name,v in [('berd',levels),('klems',klems)]:
            rate=(np.log(v[b].where(v[b]>0))-np.log(v[a].where(v[a]>0)))*100/(b-a)
            frames.append(rate.rename(name))
        d=pd.concat(frames,axis=1).dropna().reset_index()
        z=group_sample(d)
        if len(z): rows.append(gap_by_country(z,['berd','klems']).reset_index().assign(start=a,end=b,cells=len(z)))
    pd.concat(rows).to_csv(out/'research_spending_surveys.csv',index=False)


def durable_tfp(out):
    d=pd.read_csv(OUT.parent/'growth_patterns/annual.csv.gz')
    rows=[]
    for sample,equipment,durable in [('manufacturing',EQUIPMENT,['C24-C25','C31-C33']),
                                     ('north35',['333','334','335','336'],['321','327','331','332','337','339'])]:
        p=d[d['sample']==sample].copy()
        if sample=='north35': p=p[p.industry.str.startswith('3') & p.industry.ne('324')].copy()
        for label,span in [('early',EARLY),('peak',PRE)]:
            cols=['tfp','go_tfp'] if sample=='north35' else ['tfp']
            losses=(period(p,cols,span)-period(p,cols,LATE)).reset_index()
            losses['group']=np.select([losses.industry.isin(equipment),losses.industry.isin(durable)],
                                      ['equipment','other_durable'],default='rest')
            rows.append(losses.groupby(['country','group'])[cols].mean().reset_index().assign(sample=sample,base=label))
    pd.concat(rows).to_csv(out/'durable_tfp.csv',index=False)


def import_competition(out,panel):
    trade=pd.read_csv(OUT.parent/'industry_mechanisms/import_competition.csv.gz')
    trade['industry']=trade['product'].map(industry_map('manufacturing10',trade['product'].unique()))
    sales=trade.groupby(KEY+['year'])[['chinese_sales','all_sales']].sum()
    share=(100*sales.chinese_sales/sales.all_sales).unstack('year')
    slow=(period(panel,['tfp'],EARLY)-period(panel,['tfp'],(2013,2019))).tfp.rename('slow')
    estimates=[]
    for start,end in [(2000,2007),(2007,2012)]:
        cells=(share[end]-share[start]).rename('penetration').to_frame().join(slow).dropna().reset_index()
        gap=gap_by_country(group_sample(cells),['penetration']).penetration.mean()
        for group,z in [('manufacturing',cells),('equipment',cells[cells.industry.isin(EQUIPMENT)])]:
            for res in fit(z,'slow',['penetration']):
                estimates.append(dict(start=start,end=end,sample=group,equipment_exposure_gap=gap,**res,
                                      heldout_mse_gain=validate(z,'slow',['penetration'])['heldout_mse_gain']))
    pd.DataFrame(estimates).to_csv(out/'import_competition_tests.csv',index=False)


def boom_reversal(out,panel):
    base=period(panel,['tfp'],EARLY).rename(columns={'tfp':'initial'})
    base=base.join(period(panel,['tfp'],PRE).rename(columns={'tfp':'boom'}))
    base=base.join(period(panel,['tfp'],LATE).rename(columns={'tfp':'subsequent'})).reset_index()
    base['drop']=base.initial-base.subsequent
    rows=[]
    for label,obs in [('all',base),('equipment',base[base.industry.isin(EQUIPMENT)])]:
        for y,x in [('initial',['boom']),('subsequent',['boom']),('subsequent',['boom','initial']),('drop',['boom'])]:
            for result in fit(obs,y,x):
                if result['term']=='boom':
                    rows.append(dict(cohort=label,**result,heldout_mse_gain=validate(obs,y,x)['heldout_mse_gain']))
    pd.DataFrame(rows).to_csv(out/'boom_reversal.csv',index=False)


def geography(out):
    z=pd.read_csv(out/'country_contrasts.csv').query('test=="TFP" and case=="all"')
    groups={'euro_area_2007':['AUT','DEU','ESP','FRA','ITA'],'outside_euro_area':['CAN','CZE','DNK','GBR','JPN','USA'],
            'Spain_Italy':['ESP','ITA'],'Canada':['CAN'],'United_States':['USA'],'Japan':['JPN']}
    parts=[]
    for label,cs in groups.items():
        parts.append(z[z.country.isin(cs)].groupby('period')[['early_gap','late_gap','change']].mean().reset_index().assign(group=label,countries=len(cs)))
    pd.concat(parts).to_csv(out/'regional_timing.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    out=parser.parse_args().output
    panel=pd.read_csv(out/'annual_evidence.csv.gz')
    durability(out,panel)
    research_spending(out,panel)
    credit(out,panel)
    geography(out)
    durable_tfp(out)
    import_competition(out,panel)
    boom_reversal(out,panel)
