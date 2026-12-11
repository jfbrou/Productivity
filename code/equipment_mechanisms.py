"""Test competing explanations for the post-crisis equipment productivity reversal."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from equipment_mechanisms_data import OUT, KEY, TEN
from international_growth_patterns import EQUIPMENT, EARLY, LATE
from international_mechanisms import fit, validate

PRE = (2005,2007)
CRISIS = (2008,2009)
REBOUND = (2010,2011)
FIRST = (2012,2015)
LAST = (2016,2019)
COSTS = [f'{v}_{s}_contribution' for s in ['quantity','price'] for v in ['capital','labor','intermediates']]
COHORTS = {
    'TFP':['tfp'], 'accounts':['tfp','go_tfp','price','go',*COSTS,'wedge_growth','chain_remainder'],
    'industry_statistics':['tfp','producer_prices','industrial_output'],
    'demand':['tfp','orders','export_orders','demand_limit'], 'financing':['tfp','finance_limit'],
    'supply_constraints':['tfp','material_limit','labor_limit'], 'intangibles':['tfp','basic','extended'],
    'rd':['tfp','Kq_RD_g','Iq_RD_g','rd_va'], 'plant':['tfp','Kq_OMach_g','Kq_GFCF_g','Kq_Soft_DB_g'],
    'berd':['tfp','berd'],
}


def period(d,variables,span):
    part=d[d.year.between(*span)].groupby(KEY)[variables]
    m=part.mean().where(part.count()==span[1]-span[0]+1)
    return m.replace([np.inf,-np.inf],np.nan)


def group_sample(d,case='all'):
    """At least two equipment and two comparison branches in each country; same rows for every metric."""
    d=d.copy()
    if case=='without electrical': d=d[d.industry!='C26-C27']
    if case=='without US and UK': d=d[~d.country.isin(['USA','GBR'])]
    if case in EQUIPMENT: d=d[~d.industry.isin(EQUIPMENT) | d.industry.eq(case)]
    d['equipment']=d.industry.isin(EQUIPMENT)
    counts=d.groupby(['country','equipment']).size().unstack(fill_value=0).reindex(columns=[False,True],fill_value=0)
    keep=counts.index[(counts[False]>=2)&(counts[True]>=(1 if case in EQUIPMENT else 2))]
    return d[d.country.isin(keep)]


def gap_by_country(d,vals):
    means=d.groupby(['country','equipment'])[vals].mean()
    return means.xs(True,level='equipment')-means.xs(False,level='equipment')


def period_checks(d,out):
    summary,country=[],[]
    pairs={'quieter_windows':(EARLY,LATE),'precrisis':(PRE,LATE),'crisis':(PRE,CRISIS),'rebound':(PRE,REBOUND),
           'first_recovery':(PRE,FIRST),'later_recovery':(PRE,LAST),'full_post':(PRE,(2008,2019)),
           'pre2000':((1996,2000),LATE),'pre2001_07':((2001,2007),LATE),
           'research_surveys':((2008,2010),(2015,2017))}
    for name,variables in COHORTS.items():
        for label,(a,b) in pairs.items():
            m0,m1=period(d,variables,a),period(d,variables,b)
            obs=m0.add_suffix('_a').join(m1.add_suffix('_b')).dropna().reset_index()
            for case in ['all','without electrical','without US and UK',*EQUIPMENT]:
                z=group_sample(obs,case)
                if z.empty: continue
                cols=[k+suffix for k in variables for suffix in ['_a','_b']]
                gaps=gap_by_country(z,cols)
                for k in variables:
                    f=pd.DataFrame({'early_gap':gaps[k+'_a'],'late_gap':gaps[k+'_b']})
                    f['change']=f.late_gap-f.early_gap
                    meta=dict(test=name,period=label,case=case,variable=k)
                    country.append(f.reset_index().assign(**meta))
                    mean=f.mean()
                    radius=t.ppf(.975,len(f)-1)*f.change.std()/np.sqrt(len(f)) if len(f)>1 else np.nan
                    summary.append(dict(**meta,**mean,cells=len(z),countries=len(f),negative=(f.change<0).sum(),
                                        low=mean.change-radius,high=mean.change+radius))
    pd.DataFrame(summary).to_csv(out/'group_comparisons.csv',index=False)
    pd.concat(country,ignore_index=True).to_csv(out/'country_contrasts.csv',index=False)


def crisis_predictors(d,out):
    # Positive growth losses and worsening constraints have the same sign as the later TFP slowdown.
    specs={'orders_hit':('orders',PRE,CRISIS,1),'finance_hit':('finance_limit',PRE,CRISIS,-1),
           'demand_hit':('demand_limit',PRE,CRISIS,-1),'production_hit':('va_growth',PRE,CRISIS,1),
           'capital_hit':('Kq_OMach_g',PRE,(2008,2011),1),'rd_hit':('Iq_RD_g',PRE,(2008,2011),1),
           'rd_stock_hit':('Kq_RD_g',PRE,(2008,2011),1)}
    z=pd.DataFrame(index=d.groupby(KEY).size().index)
    for k,(var,early,late,sign) in specs.items():
        z[k]=sign*(period(d,[var],early)-period(d,[var],late))[var]
    for label,span in [('late',LATE),('first',FIRST),('later',LAST)]:
        z[label]=(period(d,['tfp'],EARLY)-period(d,['tfp'],span)).tfp
    for v in ['finance_limit','rd_va','material_limit','demand_limit']:
        z['pre_'+v]=period(d,[v],PRE)[v]
    z['pre_boom']=period(d,['tfp'],PRE).tfp
    z=z.reset_index()
    z.to_csv(out/'crisis_cells.csv',index=False)
    specs=[*specs,'pre_boom','pre_rd_va','pre_finance_limit',['orders_hit','finance_hit'],['rd_hit','capital_hit'],
           ['pre_finance_limit','pre_demand_limit','pre_boom'],['pre_finance_limit','finance_hit']]
    models=[]
    for sample,obs in [('manufacturing',z),('equipment',z[z.industry.isin(EQUIPMENT)])]:
        for spec in specs:
            xs=spec if isinstance(spec,list) else [spec]
            for outcome in ['late','first','later']:
                eligible=obs.dropna(subset=[outcome,*xs])
                rows=fit(eligible,outcome,xs)
                if not rows: continue
                check=validate(eligible,outcome,xs)
                for row in rows:
                    models.append(dict(**row,sample=sample,heldout_mse_gain=check['heldout_mse_gain']))
    pd.DataFrame(models).to_csv(out/'crisis_predictions.csv',index=False)


def cyclical_benchmark(d,out):
    # Use the mean real VA growth of the seven non-equipment branches as the business-cycle indicator.
    # For a control branch omit that branch from its own indicator.
    d=d.copy()
    other=~d.industry.isin(EQUIPMENT)
    totals=d.va_growth.where(other,0).groupby([d.country,d.year]).transform('sum')
    n=other.groupby([d.country,d.year]).transform('sum')
    d['cycle']=(totals-d.va_growth.where(other,0))/(n-other.astype(int))
    d['orders_change']=d.groupby(KEY).orders.diff()
    results=[]
    for variable in ['cycle','orders_change','orders']:
        for training in [(1997,2007),(1997,2004)]:
            records=[]
            for (c,i),v in d.groupby(KEY):
                tr=v[v.year.between(*training)][[variable,'tfp']].dropna()
                if len(tr)<training[1]-training[0]+1 or tr[variable].std()<1e-6: continue
                beta=np.cov(tr[variable],tr.tfp,ddof=0)[0,1]/tr[variable].var(ddof=0)
                z=v[['country','industry','year','tfp',variable]].copy()
                z['cyclical_fit']=beta*(z[variable]-tr[variable].mean())
                z['slope']=beta
                records.append(z)
            if not records: continue
            stack=pd.concat(records)
            # All reported regimes use the same surveyed industries for a given fitted model.
            complete=stack[stack.year>=1997].groupby(KEY)[['tfp','cyclical_fit']].count().min(axis=1)
            valid=complete[complete==23].index
            stack=stack[stack.set_index(KEY).index.isin(valid)].copy()
            for era,span in [('crisis',CRISIS),('rebound',REBOUND),('late',LATE),('first',FIRST),('later',LAST)]:
                comp=period(stack,['tfp','cyclical_fit','slope'],span)-period(stack,['tfp','cyclical_fit','slope'],EARLY)
                obs=comp.dropna().reset_index()
                for case in ['all','without electrical','without US and UK']:
                    z=group_sample(obs,case)
                    if z.empty: continue
                    contrast=gap_by_country(z,['tfp','cyclical_fit'])
                    results.append(dict(exposure=variable,training_end=training[1],outcome=era,case=case,
                                        actual=contrast.tfp.mean(),predicted=contrast.cyclical_fit.mean(),
                                        residual=(contrast.tfp-contrast.cyclical_fit).mean(),
                                        countries=z.country.nunique(),cells=len(z)))
    pd.DataFrame(results).to_csv(out/'precrisis_cycle_predictions.csv',index=False)


def main(out):
    d=pd.read_csv(out/'annual_evidence.csv.gz').sort_values(KEY+['year'])
    period_checks(d,out)
    crisis_predictors(d,out)
    cyclical_benchmark(d,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
