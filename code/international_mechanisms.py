"""Test explanations for cross-country differences in the timing and size of industry slowdowns."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import stdtrit

from international_detail_data import (BROAD, MFG, EXTENSION, INPUT, ISO, balanced, lp_sources,
                                       modern_sources, stan_sources, transformation_sources, vintage_2019)
from international_industries import network_mapping
from international_trade_exposures import OUTPUT, ROOT

WINDOWS = {'boom':(1996,2000),'base':(1996,2004),'middle':(2001,2004),'early':(2005,2007),
           'crisis':(2008,2009),'rebound':(2010,2011),'late':(2012,2019),'first':(1996,1998),
           'second':(1999,2001),'post':(2005,2019)}
TEN = [g for g in MFG if g!='C19']
WORLD = ['A','B','C','D-E','F','G+I','H','J+M+N','K','L']
KEY = ['country','industry']
DETAIL = EXTENSION/'results/industry_detail'


def moments(growth,end):
    return {k:growth.loc[a:min(end,b)].mean() for k,(a,b) in WINDOWS.items()}


def panels(source):
    for name,groups in [('market11',BROAD),('manufacturing10',TEN)]:
        yield name,balanced(source,groups,1995,2019,name,with_output=True)
    world = {}
    for src in [transformation_sources(),transformation_sources(True),lp_sources(),stan_sources()]:
        eligible = balanced(src,WORLD,1995,2018,'world_market','persons',with_output=True)
        for country,record in eligible.items():
            world.setdefault(country,record)
    yield 'world_market',world


def period_cells(panel):
    frames = []
    for country,(growth,weights,_,output) in panel.items():
        end = growth.index.max()
        values = {'g_'+k:v for k,v in moments(growth,end).items()}
        values.update({'y_'+k:v for k,v in moments(output,end).items()})
        v = pd.DataFrame(values)
        v['weight'] = weights.iloc[0]
        frames.append(v.rename_axis('industry').reset_index().assign(country=country))
    d = pd.concat(frames,ignore_index=True)
    for k in ['early','crisis','rebound','late','post']:
        d['drop_'+k] = d.g_base-d['g_'+k]
    d['drop_2000'] = d.g_boom-d.g_middle
    d['drop_late_middle'] = d.g_middle-d.g_late
    d['early_independent'] = d.g_first-d.g_early
    d['late_independent'] = d.g_second-d.g_late
    d['crisis_output_hit'] = d.y_early-d.y_crisis
    return d


def industry_map(name,products):
    manufacturing = {code:g for g,parts in zip(MFG,
        ['C10T12','C13T15','C16 C17_18','C19','C20 C21','C22 C23','C24A C24B C25',
         'C26 C27','C28','C29 C301 C302T309','C31T33'],strict=True) for code in parts.split()}
    if name=='manufacturing10':
        return {c:g for c,g in manufacturing.items() if g in TEN}
    sections = network_mapping(True)
    if name=='world_market':
        sections.update({'G':'G+I','I':'G+I','K':'K','L':'L'})
    keep = WORLD if name=='world_market' else BROAD
    return {p:sections[p[0]] for p in products if sections.get(p[0]) in keep}


def trade_features(name,end,sales,imports,absorption):
    groups = industry_map(name,sales['product'].unique())
    goods = sales.assign(industry=sales['product'].map(groups)).groupby(KEY+['destination']).sales.sum().unstack(fill_value=0.)
    output = goods.sum(axis=1)
    # Own sales include both intermediate and final purchases; all remaining shipments cross a border.
    for country in goods.index.get_level_values('country').unique():
        goods.loc[country,country] = 0.
    weights = goods.div(output.where(output>0),axis=0)
    share = weights.sum(axis=1)
    valid = absorption.loc[1995:end].dropna(axis=1).columns.intersection(weights.columns)
    known = weights[valid].sum(axis=1)
    growth = 100*np.log(absorption.loc[1995:end,valid]).diff()
    # Give unobserved destinations the industry’s mean observed foreign-partner growth.
    # For zero exporters the external shock is zero. Report which exporters fail the coverage test.
    shocks = {}
    for period,v in moments(growth,end).items():
        shocks[period] = ((weights[valid] @ v) / known.where(known>0)*share).where(share>1e-10,0)
    df = pd.DataFrame({'export_share':share,'partner_coverage':known/share.where(share>1e-10)})
    for k in ['early','crisis','late','post']:
        df['foreign_'+k] = (shocks['base']-shocks[k]).where((df.partner_coverage>=.75)|(share<=1e-10))
    tot = imports.assign(industry=imports['product'].map(groups)).groupby(KEY+['year'])[['chinese_sales','all_sales']].sum()
    pen = (100*tot.chinese_sales/tot.all_sales.where(tot.all_sales>0)).unstack()
    # Changes in percentage points of home absorption of the same product, including intermediates.
    df['china_pre'] = pen[2004]-pen[1995]
    df['china_wto'] = pen[2007]-pen[2000]
    df['china_placebo'] = pen[2019]-pen[2012]
    return df.reset_index()


def customer_features(name,panel,base_sales,intermediates,buyers):
    """Fixed 1995 sales to known customers times changes in those customers' real VA growth."""
    end=next(iter(panel.values()))[0].index.max()
    sectors=industry_map(name,base_sales['product'].unique())
    total=base_sales.assign(industry=base_sales['product'].map(sectors)).groupby(KEY).sales.sum()
    f=intermediates[intermediates.country.isin(panel)].copy()
    f['industry']=f['product'].map(sectors)
    f=f.groupby(KEY+['destination','customer'],as_index=False).sales.sum()
    f['foreign']=f.country.ne(f.destination)
    # Remove the home industry's own activity, including the parent manufacturing group for a branch.
    sector=f.industry.replace(dict.fromkeys(TEN,'C')) if name=='manufacturing10' else f.industry
    overlap=f.customer.eq(sector)
    if name=='world_market':
        overlap |= (f.industry.eq('G+I')&f.customer.isin(['G','I']))|(f.industry.isin(['K','L'])&f.customer.eq('K+L'))
    f=f[f.foreign|~overlap]
    changes=[]
    for c,record in buyers.items():
        m=moments(record[3],end)
        delta=pd.DataFrame({p:m['base']-m[p] for p in ['early','crisis','late']})
        changes.append(delta.rename_axis('customer').reset_index().assign(destination=c))
    known=f.merge(pd.concat(changes),on=['destination','customer'],validate='many_to_one')
    out = pd.DataFrame(index=total.index)
    for external,label in [(True,'foreign_buyers'),(False,'domestic_buyers')]:
        flow=known[known.foreign==external].copy()
        mass=flow.groupby(KEY).sales.sum()
        out[label+'_share']=mass/total
        for k in ['early','crisis','late']:
            out[label+'_'+k]=(flow.sales*flow[k]).groupby([flow.country,flow.industry]).sum()/total
    return out.reset_index()


def revisions(modern):
    old=balanced(vintage_2019(),TEN,2000,2015,'old')
    new=balanced(modern,TEN,2000,2015,'new')
    rows=[]
    for c in sorted(old.keys()&new.keys()):
        for v,record in [('old',old[c]),('new',new[c])]:
            g=record[0]
            s=g.loc[2001:2004].mean()-g.loc[2005:2015].mean()
            rows.append(s.rename('slowdown').rename_axis('industry').reset_index().assign(country=c,vintage=v))
    return pd.concat(rows).pivot(index=KEY,columns='vintage',values='slowdown').reset_index()


def sector_predictions(train,test,y,x):
    """Estimate industry and exposure coefficients with country intercepts absorbed."""
    labels=sorted(train.industry.unique())
    def design(d):
        dummy=pd.get_dummies(d.industry,dtype=float).reindex(columns=labels,fill_value=0.)
        return pd.concat([dummy.iloc[:,1:],d[x]],axis=1)
    a=design(train)
    ac=(a-a.groupby(train.country).transform('mean')).to_numpy()
    v=train[y]-train.groupby('country')[y].transform('mean')
    beta=np.linalg.lstsq(ac,v,rcond=None)[0]
    return design(test).to_numpy()@beta


def validate(data,y,x):
    """Predict differences between industries in a held-out country, relative to its own mean."""
    d=data[KEY+[y,*x]].dropna()
    all_errors=[]
    for c in d.country.unique():
        train,test=d[d.country!=c],d[d.country==c]
        test=test[test.industry.isin(train.industry.unique())]
        if len(test)<2: continue
        observed=test[y].to_numpy()
        ref=observed-sector_predictions(train,test,y,[])
        err=observed-sector_predictions(train,test,y,x)
        all_errors.append((np.sum((ref-ref.mean())**2),np.sum((err-err.mean())**2)))
    ref,err=np.sum(all_errors,axis=0)
    return dict(outcome=y,regressors='+'.join(x),countries=len(all_errors),
                heldout_mse_gain=1-err/ref)


def residuals(d,variables,effects):
    # Absorb country means first so the remaining fixed-effect projection has at most 13 columns.
    values = d[variables].to_numpy(float)
    if effects==('industry',):
        return values-d.groupby('industry')[variables].transform('mean').to_numpy(),d.industry.nunique()
    values=values-d.groupby('country')[variables].transform('mean').to_numpy()
    industries=pd.get_dummies(d.industry,drop_first=True,dtype=float)
    controls=(industries-industries.groupby(d.country).transform('mean')).to_numpy()
    return values-controls @ np.linalg.lstsq(controls,values,rcond=None)[0],d.country.nunique()+np.linalg.matrix_rank(controls)


def fit(data,y,x,effects=('country','industry')):
    """Equal cell weights. CR1 standard errors clustered by country and finite-sample t intervals."""
    d = data[KEY+[y,*x]].dropna().copy()
    if d.duplicated(KEY).any():
        raise ValueError('Each country-industry must enter once')
    if len(d)<20 or d.country.nunique()<5: return []
    a,k = residuals(d,[y,*x],effects)
    yy,X = a[:,0],a[:,1:]
    if np.linalg.matrix_rank(X)<len(x): return []
    beta = np.linalg.lstsq(X,yy,rcond=None)[0]
    err = yy-X @ beta
    cluster = pd.DataFrame(X*err[:,None]).groupby(d.country.to_numpy()).sum().to_numpy()
    n, nc = len(d),len(cluster)
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ (cluster.T @ cluster) @ bread * (nc/(nc-1))*((n-1)/(n-k-len(x)))
    se = np.sqrt(np.diag(cov))
    crit = stdtrit(nc-1,.975)
    jack = []
    for c in d.country.unique():
        v,_ = residuals(d[d.country!=c],[y,*x],effects)
        if np.linalg.matrix_rank(v[:,1:])==len(x): jack.append(np.linalg.lstsq(v[:,1:],v[:,0],rcond=None)[0])
    rows = []
    for j,variable in enumerate(x):
        rows.append(dict(outcome=y,regressors='+'.join(x),term=variable,effects='+'.join(effects),
                         cells=n,countries=nc,industries=d.industry.nunique(),beta=beta[j],se_country=se[j],
                         low=beta[j]-crit*se[j],high=beta[j]+crit*se[j],
                         loo_min=np.min(jack,axis=0)[j],loo_max=np.max(jack,axis=0)[j],
                         partial_r2=1-(err@err)/(yy@yy)))
    return rows


def investigate(d):
    rows=[]
    pairs = [('g_middle','g_boom'),('g_late','g_boom'),('drop_late_middle','g_boom'),
             ('late_independent','early_independent'),('drop_early','crisis_output_hit'),
             ('drop_crisis','crisis_output_hit'),('drop_rebound','crisis_output_hit'),
             ('drop_late','crisis_output_hit')]
    for period in ['early','crisis','late','post']:
        pairs.append(('drop_'+period,'foreign_'+period))
    for label in ['foreign_buyers','domestic_buyers']:
        for period in ['early','crisis','late']:
            pairs.append(('drop_'+period,label+'_'+period))
    pairs.extend([('drop_early','china_wto'),('drop_late','china_wto'),
                  ('drop_early','china_placebo'),('drop_late','china_pre')])
    for y,x in pairs:
        for effects in [('industry',),('country','industry')]:
            rows.extend(fit(d,y,[x],effects))
    rows.extend(fit(d,'drop_late',['foreign_late','china_wto','crisis_output_hit']))
    rows.extend(fit(d,'drop_late',['foreign_buyers_late','domestic_buyers_late','crisis_output_hit']))
    for k,share in [('foreign','export_share'),('foreign_buyers','foreign_buyers_share'),
                    ('domestic_buyers','domestic_buyers_share')]:
        for period in ['early','late']:
            rows.extend(fit(d,'drop_'+period,[k+'_'+period,share]))
    rows.extend(fit(d,'drop_late',['initial_output_per_worker'],effects=('industry',)))
    rows.extend(fit(d,'drop_late',['initial_country_tfp'],effects=('industry',)))
    # Check sensitivity to the most extreme 2.5% in each tail.
    for y,x in [('drop_late','crisis_output_hit'),('drop_late','foreign_late'),('drop_late','china_wto'),
                ('drop_late_middle','g_boom'),('late_independent','early_independent')]:
        trimmed=d.copy()
        for k in [y,x]:
            trimmed[k]=d[k].clip(*d[k].quantile([.025,.975]))
        for row in fit(trimmed,y,[x]):
            row['sensitivity']='winsorized'
            rows.append(row)
    return rows


def components():
    cols = {'LP1_G':'lp','LP1ConTFP':'tfp','LP1ConTangICT':'ict','LP1ConTangNICT':'other_capital',
            'LP1ConIntang':'intangibles','LP1ConLC':'labor_composition'}
    data = pd.read_csv(INPUT/'productivity-klems-basic.csv.gz',usecols=['geo_code','nace_r2_code','year','var','value'])
    data = data[data.geo_code.isin(ISO)&data['var'].isin(cols)&data.year.between(1996,2019)].copy()
    data['country']=data.geo_code.map(ISO)
    data['industry']=data.nace_r2_code
    d=data.pivot(index=KEY+['year'],columns='var',values='value').rename(columns=cols)
    terms=list(cols.values())[1:]
    rows,checks=[],[]
    for label,sectors in [('broad',['A','B','C','D-E','F','G','H','I','J','K','L','M-N','R-S']),
                           ('manufacturing',TEN)]:
        v=d[d.index.get_level_values('industry').isin(sectors)].dropna()
        kept=v.groupby(level=KEY).filter(lambda x:len(x)==24).reset_index()
        kept['identity_error']=(kept.lp-kept[terms].sum(axis=1)).abs()
        errors=kept.groupby(KEY).identity_error.max().rename('max_accounting_error').reset_index()
        checks.extend(errors.assign(panel=label,passes=errors.max_accounting_error<=.002).to_dict('records'))
        kept=kept.merge(errors.loc[errors.max_accounting_error<=.002,KEY],on=KEY,validate='many_to_one')
        # Single-branch country effects identify no contrasts, so remove these countries.
        kept=kept.groupby('country').filter(lambda x:x.industry.nunique()>=3)
        if kept.empty:raise ValueError('Empty source decomposition')
        gap = (kept.lp-kept[terms].sum(axis=1)).abs().max()
        if gap>0.002:raise ValueError(f'EU KLEMS identity fails: {gap}')
        for (c,i),cell in kept.groupby(KEY):
            byyear = cell.set_index('year')[list(cols.values())]
            vals = moments(byyear,2019)
            row=dict(panel=label,country=c,industry=i)
            for vname in byyear:
                for per in ['boom','middle','early','crisis','late','base','post']:
                    row[vname+'_'+per]=vals[per][vname]
                for per in ['early','crisis','late','post']:
                    row['drop_'+vname+'_'+per]=vals['base'][vname]-vals[per][vname]
            rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(checks)


def run(out):
    sales=pd.read_csv(out/'sales_1995.csv.gz')
    purchases=pd.read_csv(out/'import_competition.csv.gz')
    intermediates=pd.read_csv(out/'intermediate_1995.csv.gz')
    pwt=pd.read_stata(ROOT/'data/pwt110.dta',columns=['countrycode','year','rdana','cgdpo','emp','ctfp'])
    absorption=pwt.pivot(index='year',columns='countrycode',values='rdana').where(lambda x:x>0)
    p0=pwt[pwt.year.eq(1995)].set_index('countrycode')
    p0['initial_output_per_worker']=np.log(p0.cgdpo/p0.emp)
    p0['initial_country_tfp']=np.log(p0.ctfp.where(p0.ctfp>0))
    prior=pd.read_csv(DETAIL/'country_industries.csv').query('split==2004 and not omit_crisis')
    outcomes,models,timing=[],[],[]
    modern=modern_sources()
    scope=dict(panels(modern))
    # Where national and EU series overlap, keep the national benchmark already used in the paper.
    buyers={**balanced(lp_sources(),BROAD,1995,2019,'buyers','hours',with_output=True),**scope['market11']}
    for name,panel in scope.items():
        end=2018 if name=='world_market' else 2019
        cells=period_cells(panel).merge(trade_features(name,end,sales,purchases,absorption),on=KEY,how='left',validate='one_to_one')
        customers=customer_features(name,panel,sales,intermediates,buyers)
        cells=cells.merge(customers,on=KEY,how='left',validate='one_to_one')
        cells=cells.join(p0[['initial_output_per_worker','initial_country_tfp']],on='country',validate='many_to_one')
        # Every 1996–2004 versus 2005–end industry outcome must reproduce the previous investigation.
        old=prior[prior['sample']==name].set_index(KEY).sort_index()
        new=cells.set_index(KEY).sort_index()
        pd.testing.assert_index_equal(new.index,old.index)
        np.testing.assert_allclose(new.drop_post,old.slowdown,atol=1e-10)
        cells['sample']=name
        outcomes.append(cells)
        models.extend(dict(sample=name,**r) for r in investigate(cells))
        for c,cc in [('all',cells),*cells.groupby('country')]:
            for threshold in [0,.5,1]:
                later=cc.drop_late>threshold
                early=cc.drop_early>threshold
                timing.append(dict(sample=name,country=c,threshold=threshold,cells=len(cc),
                                   early_and_late=(early&later).sum(),late_only=(~early&later).sum(),
                                   early_only=(early&~later).sum(),neither=(~early&~later).sum()))
    vintage=revisions(modern)
    assets,checks=components()
    breakdown,validation=[],[]
    for cells in outcomes:
        for x in [['foreign_late'],['china_wto'],['crisis_output_hit'],
                  ['foreign_buyers_late','domestic_buyers_late','crisis_output_hit']]:
            validation.append(dict(sample=cells['sample'].iloc[0],**validate(cells,'drop_late',x)))
    for label,cells in assets.groupby('panel'):
        for window in ['early','crisis','late','post']:
            y='drop_lp_'+window
            terms=['drop_'+k+'_'+window for k in ['tfp','ict','other_capital','intangibles','labor_composition']]
            a,_=residuals(cells,[y,*terms],('country','industry'))
            for j,term in enumerate(terms,1):
                breakdown.append(dict(panel=label,period=window,component=term,cells=len(cells),
                    countries=cells.country.nunique(),mean_lp=cells[y].mean(),mean_component=cells[term].mean(),
                    covariance_share=(a[:,0]@a[:,j])/(a[:,0]@a[:,0])))
            np.testing.assert_allclose(sum(r['covariance_share'] for r in breakdown[-len(terms):]),1,atol=.0002)
        cells=cells.copy()
        cells['subsequent_tfp_drop']=cells.tfp_middle-cells.tfp_late
        cells['after_early_drop']=cells.tfp_early-cells.tfp_late
        predictors=['ict_boom','intangibles_boom','other_capital_boom','tfp_boom']
        for k in ['ict_boom','intangibles_boom','other_capital_boom','labor_composition_boom','tfp_boom']:
            models.extend(dict(sample='klems_'+label,**r) for r in fit(cells,'subsequent_tfp_drop',[k]))
        for y in ['subsequent_tfp_drop','tfp_middle','tfp_late','after_early_drop']:
            models.extend(dict(sample='klems_'+label,**r) for r in fit(cells,y,predictors))
        for x in [predictors,['tfp_boom'],['ict_boom','intangibles_boom']]:
            validation.append(dict(sample='klems_'+label,**validate(cells,'subsequent_tfp_drop',x)))
        for group in cells.industry.unique():
            rest=cells[cells.industry!=group]
            models.extend(dict(sample='klems_'+label,sensitivity='drop_'+group,**r)
                          for r in fit(rest,'subsequent_tfp_drop',predictors))
        robust=cells.copy()
        for col in ['subsequent_tfp_drop',*predictors]:
            robust[col]=cells[col].clip(*cells[col].quantile([.025,.975]))
        models.extend(dict(sample='klems_'+label,sensitivity='winsorized',**r)
                      for r in fit(robust,'subsequent_tfp_drop',predictors))
    reg=pd.DataFrame(models)
    reg['sensitivity']=reg.sensitivity.fillna('baseline')
    all_cells=pd.concat(outcomes,ignore_index=True)
    mfg=all_cells[all_cells['sample']=='manufacturing10']
    ca=mfg[mfg.country=='CAN'].set_index('industry').sort_index()
    peers=mfg[mfg.country!='CAN'].groupby('industry')
    contrast=ca[['weight']].rename(columns={'weight':'canada_opening_share'})
    for period in ['early','crisis','late']:
        column='drop_'+period
        contrast['canada_'+period]=ca[column]
        contrast['peer_mean_'+period]=peers[column].mean()
        contrast['canada_excess_'+period]=contrast['canada_'+period]-contrast['peer_mean_'+period]
    for file,value in [('country_industries',all_cells),('timing',pd.DataFrame(timing)),
                       ('models',reg),('asset_cells',assets),('growth_accounting',pd.DataFrame(breakdown)),
                       ('source_checks',checks),('vintage_comparison',vintage),('heldout',pd.DataFrame(validation)),
                       ('canada_manufacturing',contrast.reset_index())]:
        value.to_csv(out/(file+'.csv'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    run(p.parse_args().output)
