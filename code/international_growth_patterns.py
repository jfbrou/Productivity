"""Compare investment supply chains, export outcomes and distributions of industry TFP growth."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr, t

from international_growth_data import OUT
from international_mechanisms import KEY, fit, validate

EARLY = (1997,2004)
LATE = (2012,2019)
EQUIPMENT = ['C26-C27','C28','C29-C30']
WINDOWS = [(1996,2000),(2001,2004),(2005,2007),(2008,2011),(2012,2015),(2016,2019)]


def annual_matrix(d,k):
    return d.pivot(index='year',columns=KEY,values=k).sort_index()


def episodes(x):
    # Count only overlapping three-year spans fully inside a window.
    smoothed = x.rolling(3).mean().iloc[2:]
    return pd.DataFrame({'mean':x.mean(),'positive':x.clip(lower=0).mean(),'negative':x.clip(upper=0).mean(),
                         'q10':x.quantile(.1),'median':x.median(),'q90':x.quantile(.9),'sd':x.std(),
                         'boom3_pct':100*(smoothed>2).mean(),'bust3_pct':100*(smoothed< -2).mean()})


def corr_pairs(x):
    c,i=x.columns.codes
    r=x.corr().to_numpy()
    return dict(same_country=r[(c==c[:,None])&(i!=i[:,None])].mean(),
                same_industry=r[(c!=c[:,None])&(i==i[:,None])].mean(),
                neither=r[(c!=c[:,None])&(i!=i[:,None])].mean())


def distribution(p,out):
    rows,correlations=[],[]
    for sample,d in p.groupby('sample'):
        if d.year.max()<2019 or d.country.nunique()<2: continue
        for k in ['tfp','scaled_go','go_tfp']:
            if d[k].isna().all(): continue
            x=annual_matrix(d,k)
            a,b=x.loc[slice(*EARLY)],x.loc[slice(*LATE)]
            for label,z in [('early',a),('late',b),('shift_only',a+(b.mean()-a.mean()))]:
                rows.append(episodes(z).reset_index().assign(sample=sample,measure=k,window=label))
                if label!='shift_only': correlations.append(dict(sample=sample,measure=k,window=label,**corr_pairs(z)))
    pd.concat(rows,ignore_index=True).to_csv(out/'episodes.csv',index=False)
    pd.DataFrame(correlations).to_csv(out/'synchronization.csv',index=False)


def growth_cells(d, measure, early=EARLY, late=LATE):
    x=annual_matrix(d,measure)
    def mean(w): return x.loc[slice(*w)].mean()
    a,b=mean(early),mean(late)
    return pd.DataFrame({'early':a,'late':b,'slow':a-b,'first':mean((1996,1999)),
                         'short':a-mean((2005,2007))}).reset_index()


def investment(p,inv,out):
    results,branches,validation=[],[],[]
    for sample in ['market','manufacturing','go_manufacturing','archive',*sorted(s for s in p['sample'].unique() if s.startswith('historical_'))]:
        d=p[p['sample']==sample]
        name='market' if sample=='market' else 'manufacturing'
        for k in (['tfp','scaled_go','go_tfp'] if sample=='go_manufacturing' else ['tfp']):
            tests={'main':(EARLY,LATE),'no_electronics':(EARLY,LATE),'pre2000':((1996,2000),LATE),
                   'including_crisis':(EARLY,(2005,2019)), 'opening_boom_control':((2000,2004),LATE)}
            if sample=='archive': tests={'archive_dates':((2001,2004),(2012,2015))}
            if sample.startswith('historical_'):
                if d.year.max()<2012: continue
                tests={'short_archive':(EARLY,(2012,int(d.year.max())))}
            if sample=='manufacturing': tests['archive_dates']=((2001,2004),(2012,2015))
            for label,(early,late) in tests.items():
                cells=growth_cells(d,k,early,late)
                for vintage in ([1995,2000] if label=='main' else [1995]):
                    shares=inv[(inv['sample']==name)&(inv.year==vintage)].drop(columns=['year','sample'])
                    z=cells.merge(shares,on=KEY,validate='one_to_one')
                    if label=='no_electronics': z=z[z.industry!='C26-C27'].copy()
                    z['weight']=z.set_index(KEY).index.map(d.drop_duplicates(KEY).set_index(KEY).weight)
                    if vintage==1995 and label in ['main','short_archive','archive_dates']:
                        branches.append(z.assign(sample=sample,measure=k,window=label))
                    for v in ['direct_investment','total_embodied','foreign_embodied']:
                        z['exposure']=10*z[v]  # one regression unit is ten percentage points of industry sales.
                        xs=['exposure','first'] if label=='opening_boom_control' else ['exposure']
                        for outcome in (['slow','early','late','short'] if label=='main' and vintage==1995 else ['slow']):
                            for model in fit(z,outcome,xs):
                                if model['term']=='exposure':
                                    results.append(dict(sample=sample,measure=k,window=label,vintage=vintage,exposure=v,**model))
                        if label=='main' and k=='tfp' and vintage==1995:
                            validation.append(dict(sample=sample,exposure=v,**validate(z,'slow',xs)))
    pd.DataFrame(results).to_csv(out/'investment_slopes.csv',index=False)
    pd.concat(branches,ignore_index=True).to_csv(out/'growth_by_industry.csv',index=False)
    pd.DataFrame(validation).to_csv(out/'investment_heldout.csv',index=False)


def wdi_logs(path):
    meta,data=json.loads(path.read_text())
    assert meta['pages']==1 and len(data)==meta['total']
    raw=pd.DataFrame([(r['countryiso3code'],int(r['date']),r['indicator']['id'],r['value']) for r in data if r['countryiso3code']],
                     columns=['destination','year','series','value']).pivot(index=['destination','year'],columns='series',values='value')
    return np.log(raw.where(raw>0))


def wdi_deflators(path):
    v=wdi_logs(path)
    relative=100*(v['NE.GDI.FTOT.CN']-v['NE.GDI.FTOT.KN']-v['NE.CON.PRVT.CN']+v['NE.CON.PRVT.KN'])
    return relative.groupby('destination').diff().unstack('year')


def footprints(p,weights,out):
    prices=wdi_deflators(out/'wdi_prices.json')
    rows, origins = [], []
    for sample in ['market','manufacturing']:
        d=p[p['sample']=='go_'+sample]
        for window,(early,late) in {'main':(EARLY,LATE),'pre2000':((1996,2000),LATE),'including_crisis':(EARLY,(2005,2019))}.items():
            cells=growth_cells(d,'go_tfp',early,late)
            # Require every annual deflator observation in both windows on the outcome side.
            pr=prices.loc[:,slice(*late)].mean(axis=1,skipna=False)-prices.loc[:,slice(*early)].mean(axis=1,skipna=False)
            z=weights[weights['sample']==sample].merge(cells[KEY+['slow']],on=KEY,how='left',validate='many_to_one')
            z=z[z.destination!='ROW'].copy()
            z['covered']=z.domar.where(z.slow.notna(),0)
            z['contribution']=z.domar*z.slow
            z['foreign']=z.contribution.where(z.country!=z.destination,0)
            z['no_electronics']=z.contribution.where(z.industry!='C26-C27',0)
            z['equipment']=z.contribution.where(z.industry.isin(EQUIPMENT),0)
            z['uncovered']=z.domar-z.covered
            if window=='main' and sample=='manufacturing':
                by_origin=z[z.slow.notna() & z.use.isin(['investment','households'])].groupby(
                    ['country','year','use','destination'])[['contribution','covered']].sum()
                origins.append(by_origin.reset_index())
            summ=z.groupby(['year','destination','use'])[['domar','covered','uncovered','contribution','foreign','no_electronics','equipment']].sum().reset_index()
            if sample=='market':
                summ[['no_electronics','equipment']]=np.nan
            summ['coverage']=summ.covered/summ.domar
            summ['supplier_country']=summ.destination.isin(d.country.unique())
            summ['relative_price_acceleration']=summ.destination.map(pr)
            rows.append(summ.assign(sample=sample,window=window))
    pd.concat(origins,ignore_index=True).to_csv(out/'supplier_origins.csv',index=False)
    footprints=pd.concat(rows,ignore_index=True)
    footprints.to_csv(out/'footprints.csv',index=False)
    tests=[]
    for (sample,window,year),g in footprints.groupby(['sample','window','year']):
        piv=g.pivot(index='destination',columns='use',values=['contribution','foreign','supplier_country','relative_price_acceleration'])
        for v in ['contribution','foreign']:
            frame=pd.DataFrame({'gap':piv[v].investment-piv[v].households,'observed':piv.relative_price_acceleration.investment,
                                'supplier':piv.supplier_country.investment}).dropna().astype(float)
            for group,test in [('all',frame),('unmeasured_origins',frame[frame.supplier==0])]:
                reg=linregress(test.gap,test.observed)
                tests.append(dict(sample=sample,window=window,year=year,group=group,signal=v,n=len(test),
                                  beta=reg.slope,pearson=reg.rvalue,spearman=spearmanr(test.gap,test.observed).statistic))
    pd.DataFrame(tests).to_csv(out/'price_validation.csv',index=False)


def export_tests(p,markets,out):
    records,models=[],[]
    for sample,measure in [('manufacturing','tfp'),('go_manufacturing','go_tfp')]:
        d=p[p['sample']==sample]
        x=annual_matrix(d,measure)
        growth={v:100*np.log(annual_matrix(markets,v)).diff() for v in ['third_share','export_share','home_share']}
        periods=[]
        for idx,(a,b) in enumerate(WINDOWS):
            f=pd.DataFrame({v:g.loc[a:b,x.columns].mean() for v,g in growth.items()})
            f['tfp']=x.loc[a:b].mean()
            periods.append(f.reset_index().assign(period=idx))
        stack=pd.concat(periods).sort_values(KEY+['period'])
        for v in ['tfp',*growth]:
            stack[v+'_next']=stack.groupby(KEY)[v].shift(-1)
        for timing in ['current','next','reverse']:
            for share in growth:
                y=share if timing=='current' else ('tfp_next' if timing=='reverse' else share+'_next')
                xvar=share if timing=='reverse' else 'tfp'
                z=stack.dropna(subset=[y,xvar]).copy()
                pair=z[KEY+['period']].copy()
                # Balanced blocks: orthogonal country-period, industry-period, and optional pair effects.
                a=z[[y,xvar]].astype(float)
                a=(a-a.groupby([pair.country,pair.period]).transform('mean')
                     -a.groupby([pair.industry,pair.period]).transform('mean')+a.groupby(pair.period).transform('mean'))
                for fe in ['country-period + industry-period','plus country-industry']:
                    if fe.startswith('plus'): a=a-a.groupby([pair.country,pair.industry]).transform('mean')
                    yy,xx=a.to_numpy().T
                    beta=xx@yy/(xx@xx)
                    residual=yy-beta*xx
                    scores=pd.Series(xx*residual,index=pair.index).groupby(pair.country).sum()
                    nc,ni,npd=pair.country.nunique(),pair.industry.nunique(),pair.period.nunique()
                    n=len(a)
                    rank=npd*(nc+ni-1)+(nc-1)*(ni-1)*fe.startswith('plus')+1
                    se=np.sqrt((scores@scores)*nc/(nc-1)*(n-1)/(n-rank))/(xx@xx)
                    ci=t.ppf(.975,nc-1)*se
                    models.append(dict(sample=sample,measure=measure,timing=timing,market=share,effects=fe,
                                       n=n,countries=nc,beta=beta,low=beta-ci,high=beta+ci,r2=1-residual@residual/(yy@yy)))
        records.append(stack.assign(sample=sample,measure=measure))
    pd.concat(records).to_csv(out/'export_periods.csv',index=False)
    pd.DataFrame(models).to_csv(out/'export_tests.csv',index=False)


def customer_investment(p,inv,weights,out):
    # The share of a producer's 1995 output ultimately purchased as investment in each destination.
    spending=pd.read_csv(out/'initial_spending.csv.gz').query('year==1995').set_index('destination').investment
    requirements=weights.query('sample=="manufacturing" and use=="investment" and year==1995').copy()
    industry=inv.query('sample=="manufacturing" and year==1995').set_index(KEY)
    requirements['share']=requirements.domar*requirements.destination.map(spending)/requirements.set_index(KEY).index.map(industry.output)
    foreign=requirements[requirements.country!=requirements.destination].copy()
    np.testing.assert_allclose(foreign.groupby(KEY).share.sum(),industry.foreign_embodied,atol=1e-9)
    v=wdi_logs(out/'wdi_prices.json')
    real=100*v[['NE.GDI.FTOT.KN','NE.CON.PRVT.KN']].groupby('destination').diff()
    def period(span): return real.loc[(slice(None),slice(*span)),:].groupby('destination').agg(
        lambda x:x.mean() if x.notna().sum()==span[1]-span[0]+1 else np.nan)
    drop=(period(EARLY)-period(LATE)).dropna()
    for k,shock in [('investment',drop['NE.GDI.FTOT.KN']),('relative',drop['NE.GDI.FTOT.KN']-drop['NE.CON.PRVT.KN'])]:
        foreign[k]=foreign.destination.map(shock)
        foreign[k+'_shock']=foreign.share*foreign[k]
    known=foreign[foreign.relative.notna()].groupby(KEY).agg(observed_share=('share','sum'),
                                      investment_shock=('investment_shock','sum'),relative_shock=('relative_shock','sum'))
    known['coverage']=known.observed_share/industry.foreign_embodied
    panel=growth_cells(p[p['sample']=='manufacturing'],'tfp').merge(known,on=KEY,validate='one_to_one')
    panel.to_csv(out/'foreign_investment_customers.csv',index=False)
    models=[]
    for v in ['investment_shock','relative_shock']:
        for xs in [[v],[v,'observed_share']]:
            validation=validate(panel,'slow',xs)
            for model in fit(panel,'slow',xs):
                if model['term']==v:
                    models.append(dict(**model,heldout_gain=validation['heldout_mse_gain']))
    pd.DataFrame(models).to_csv(out/'foreign_investment_tests.csv',index=False)


def main(out):
    p=pd.read_csv(out/'annual.csv.gz')
    inv=pd.read_csv(out/'investment_use.csv.gz')
    for sector in ['market','manufacturing','services']:
        aligned=p[p['sample']==sector].merge(p[p['sample']=='go_'+sector],on=KEY+['year'],validate='one_to_one')
        np.testing.assert_allclose(aligned.tfp_x,aligned.tfp_y,atol=1e-9)
    distribution(p,out)
    investment(p,inv,out)
    weights=pd.read_csv(out/'final_demand_weights.csv.gz')
    footprints(p,weights,out)
    customer_investment(p,inv,weights,out)
    export_tests(p,pd.read_csv(out/'markets.csv.gz'),out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
