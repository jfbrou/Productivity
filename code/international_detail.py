"""Leave-one-country-out tests of common industry slowdowns in balanced growth accounts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from international_detail_data import (BROAD, COVER, EXTENSION, MFG, OLD, balanced, historical_sources,
                                       lp_sources, modern_sources, stan_sources, transformation_sources,
                                       vintage_2019, wiod_sources)

BREAKS = [2000,2002,2004,2007,2009]
HEADLINES = {2000,2004,2007}


def build_samples():
    modern = modern_sources()
    def sample(name, src, groups, opening=1995, end=2019, labour=None, collapse=None):
        panel = balanced(src,groups,opening,end,name,labour,collapse)
        if len(panel)<3: raise ValueError(f'Insufficient coverage for {name}: {list(panel)}')
        return name, panel, ('TFP' if labour is None else 'VA per '+labour.rstrip('s'))
    nonmanufacturing = [g for g in BROAD if g!='C']
    ten = [g for g in MFG if g!='C19']
    seven = [g for g in ten if g not in ['C13-C15','C29-C30','C31-C33']]
    yield sample('market11',modern,BROAD)
    yield sample('market9',modern,[g for g in BROAD if g not in ['A','I']])
    yield sample('market20',modern,nonmanufacturing+ten)
    yield sample('market20_coarse',modern,nonmanufacturing+ten,collapse=dict.fromkeys(ten,'C'))
    yield sample('market21',modern,nonmanufacturing+MFG)
    yield sample('manufacturing11',modern,MFG)
    yield sample('manufacturing10',modern,ten)
    yield sample('manufacturing7',modern,seven)
    services = ['G','H','I','J58-J60','J61','J62-J63','K','L','M-N','R-S']
    yield sample('services10',modern,services)
    # Narrow sector-specific aggregates retain the countries that publish this finer split.
    for name, groups in {
        'chemicals_electronics':['C20','C21','C26','C27'],
        'trade':['G45','G46','G47'], 'transport':['H49','H50','H51','H52','H53'],
        'information':['J58-J60','J61','J62-J63'],
        'business_services':['M','N'], 'health':['Q86','Q87-Q88'],
    }.items():
        yield sample(name,modern,groups)
    public = sample('market_plus_public',modern,BROAD+['O','P','Q'])
    yield public
    yield sample('market_public_matched', {c:modern[c] for c in public[1]}, BROAD)
    yield sample('market11_from1999',modern,BROAD,1999,2019)
    arch = vintage_2019()
    yield sample('vintage2019',arch,ten,2000,2015)
    yield sample('vintage2023_matched_dates',modern,ten,2000,2015)
    old = historical_sources()
    yield sample('historical_mfg9',old,OLD,1995,2006)
    oldseven = [g for g in OLD if g not in ['woodpaper','electrical']]
    yield sample('historical_mfg7',old,oldseven,1995,2006)
    yield sample('historical_long_pre',old,OLD,1985,2006)
    # Identifiable groups across ISIC 3/4. Publishing, furniture and repair stay outside this boundary.
    common_codes = ['C10-C12','C13-C15','C20-C21','C22-C23','C24-C25','C28','C26-C27','C29-C30']
    old_codes = [g for g in OLD if g!='woodpaper']
    mixed = {c:(r, {**o, **{new:o[old_id] for new,old_id in zip(common_codes,old_codes)}})
             for c,(r,o) in old.items() if c in ['CHN','RUS','KOR','IND']}
    mixed.update(modern)
    yield sample('international_mfg_2009',mixed,common_codes,1995,2009)
    yield sample('international_mfg_2012',mixed,common_codes,1995,2012)
    yield sample('international_mfg_2017',mixed,common_codes,1995,2017)
    lp = lp_sources()
    yield sample('hours_market_eu',lp,BROAD,labour='hours')
    yield sample('hours_mfg_eu',lp,ten,labour='hours')
    yield sample('hours_fuller_economy',lp,BROAD+['O','P','Q'],labour='hours')
    wi = wiod_sources()
    groups = list(next(iter(wi.values()))[1])
    groups = [g for g in groups if g not in ['17t18','19','60','61','62','63']]
    mfg = '15t16 textiles 20 21t22 23 24 25 26 27t28 29 30t33 34t35 36t37'.split()
    yield sample('wiod_hours_market',wi,groups,1995,2009,'hours')
    yield sample('wiod_hours_mfg',wi,mfg,1995,2009,'hours')
    # In small countries a refinery can be absent; use a common eight-branch boundary for every country.
    wide = '15t16 textiles 21t22 24 25 26 27t28 34t35'.split()
    yield sample('wiod_hours_mfg8',wi,wide,1995,2009,'hours')
    yield sample('wiod_persons_mfg8',wi,wide,1995,2009,'persons')
    etd, transition = transformation_sources(), transformation_sources(transition=True)
    twelve = list(next(iter(etd.values()))[1])
    market = [g for g in twelve if g not in ['O+P+Q','R-U']]
    yield sample('etd_all',etd,twelve,1995,2018,'persons')
    yield sample('etd_market',etd,market,1995,2018,'persons')
    yield sample('etd_long_pre',etd,market,1990,2018,'persons')
    yield sample('transition_market',transition,market,1995,2018,'persons')
    stan = stan_sources()
    yield sample('stan_hours_market',stan,market,labour='hours')
    yield sample('stan_persons_market',stan,market,labour='persons')
    yield sample('stan_hours_mfg',stan,ten,labour='hours')
    divisions = ['C10-C12','C13-C15','C31-C33']+[f'C{i}' for i in range(16,31) if i!=19]
    yield sample('stan_persons_mfg17',stan,divisions,labour='persons')
    yield sample('stan_hours_mfg17',stan,divisions,labour='hours')
    for name,groups in [('world_market',market),('world_market8',[g for g in market if g not in ['B','L']])]:
        panel = {}
        for source,d in [('etd',etd),('transition',transition),('klems',lp),('stan',stan)]:
            first = len(COVER)
            eligible = balanced(d,groups,1995,2018,name,'persons')
            for row in COVER[first:]:
                row['source'] = source
                row['selected'] = row['included'] and row['country'] not in panel
            for c,p in eligible.items():
                panel.setdefault(c,p)
        yield name,dict(sorted(panel.items())),'VA per person'


def blocks(n, draws, length, rng):
    # Circular moving blocks stay inside their own regime. All countries share each sampled year.
    starts = rng.integers(n, size=(draws, int(np.ceil(n/length))))
    return ((starts[:,:,None]+np.arange(length))%n).reshape(draws,-1)[:,:n]


def rank_agreement(home, abroad):
    # Last axis is industry. Average ranks handle any ties.
    def ranks(x):
        return (pd.DataFrame(x.reshape(-1,x.shape[-1])).rank(axis=1).to_numpy().reshape(x.shape))
    a,b = ranks(home),ranks(abroad)
    a-=a.mean(axis=-1,keepdims=True); b-=b.mean(axis=-1,keepdims=True)
    return (a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))


def estimate(g, actual, w):
    # g is draws x countries x industries. Each donor receives equal weight.
    n = g.shape[1]
    foreign = (g.sum(axis=1,keepdims=True)-g)/(n-1)
    predicted = (foreign*w).sum(axis=2)
    fixed = (g*w).sum(axis=2)
    naive = (actual.sum(axis=1,keepdims=True)-actual)/(n-1)
    peer_w = (w.sum(axis=0)-w)/(n-1)
    flat = (foreign*peer_w).sum(axis=2)
    rmse = lambda v:np.sqrt((v*v).mean(axis=1))
    err, ref = rmse(actual-predicted), rmse(actual-naive)
    rank = rank_agreement(g,foreign)
    stats = dict(actual=actual.mean(axis=1),predicted=predicted.mean(axis=1),
                 country_sd=actual.std(axis=1),prediction_sd=predicted.std(axis=1),
                 rmse=err,peer_mean_rmse=ref,gain_pp=ref-err,
                 relative_mse_gain=1-(err/ref)**2,
                 exposure_gain_pp=rmse(actual-flat)-err,
                 fixed_target_gain_pp=rmse(fixed-(fixed.sum(axis=1,keepdims=True)-fixed)/(n-1))-rmse(fixed-predicted),
                 median_industry_rank=np.nanmedian(rank,axis=1))
    # Equal-weight ANOVA of the balanced country-by-industry changes in each draw.
    x = g-g.mean(axis=(1,2),keepdims=True)
    country_effect = x.mean(axis=2,keepdims=True)
    industry_effect = x.mean(axis=1,keepdims=True)
    total_var = np.mean(x*x,axis=(1,2))
    for label, part in [('country',country_effect),('industry',industry_effect),
                        ('interaction',x-country_effect-industry_effect)]:
        stats['variance_'+label] = np.mean(part**2,axis=(1,2))/total_var
    np.testing.assert_allclose(sum(stats['variance_'+k] for k in ['country','industry','interaction']),1)
    return stats, (foreign,predicted,fixed,naive,rank)


def held_out_halves(g, y, weights):
    """All test countries face identical foreign industry changes in each split."""
    rng = np.random.default_rng(1950)
    n = len(y)
    splits = np.stack([rng.permutation(n) for _ in range(256)])
    donors, targets = splits[:,:n//2], splits[:,n//2:]
    pred = np.einsum('bi,bki->bk', g[donors].mean(axis=1), weights[targets])
    actual = y[targets]
    errors = actual-pred
    ref = actual-y[donors].mean(axis=1,keepdims=True)
    gain = np.sqrt(np.mean(ref**2,axis=1))-np.sqrt(np.mean(errors**2,axis=1))
    centered = errors-errors.mean(axis=1,keepdims=True)
    target_dispersion = actual-actual.mean(axis=1,keepdims=True)
    return dict(half_gain_pp=gain.mean(),half_improved=(gain>0).mean(),
                half_dispersion_explained=1-(centered**2).sum()/(target_dispersion**2).sum())


def recovery_windows(name,panel,measure):
    """Compare pre-break growth with expansions on either side of the financial crisis."""
    for country,(g,w,y) in panel.items():
        end = y.index.max()
        if y.index.min()!=1996 or end<2018:
            continue
        home = g @ w.iloc[0]
        for split in [2000,2004]:
            pre,within_pre = y.loc[:split].mean(),home.loc[:split].mean()
            for begin,finish in [(2005,2007),(2008,2009),(2010,end),(2012,end),(2015,end)]:
                actual = pre-y.loc[begin:finish].mean()
                within = within_pre-home.loc[begin:finish].mean()
                yield dict(sample=name,country=country,measure=measure,split=split,post_start=begin,
                           post_end=finish,pre_growth=pre,post_growth=pre-actual,actual=actual,fixed=within)


def investigate(name, panel, measure, draws, summaries, countries, industries, sampling, country_industries):
    codes = list(panel)
    first = panel[codes[0]]
    labels, years = first[0].columns, first[0].index.to_numpy()
    for growth,weights,observed in panel.values():
        pd.testing.assert_index_equal(growth.columns,labels)
        np.testing.assert_array_equal(growth.index,years)
        np.testing.assert_allclose(weights.sum(axis=1),1,atol=1e-12)
        assert observed.notna().all()
    G = np.stack([p[0].to_numpy() for p in panel.values()],axis=1)
    Y = np.column_stack([p[2] for p in panel.values()])
    weights = np.stack([p[1].iloc[0].to_numpy() for p in panel.values()])
    mean_w = np.stack([p[1].mean().to_numpy() for p in panel.values()])
    for split in BREAKS:
        for omit in ([False,True] if name in ['market11','market20','manufacturing10','hours_market_eu']
                      and split in (2000,2004) else [False]):
            include = ~np.isin(years,[2008,2009]) if omit else np.ones(len(years),dtype=bool)
            pre, post = (years<=split)&include, (years>split)&include
            if min(pre.sum(),post.sum())<3: continue
            delta = lambda x: x[pre].mean(axis=0)-x[post].mean(axis=0)
            g,y = delta(G)[None],delta(Y)[None]
            info = dict(sample=name,measure=measure,countries=len(codes),industries=len(labels),
                        opening=years[0]-1,end=years[-1],split=split,omit_crisis=omit)
            result,(foreign,pred,fixed,naive,rank) = estimate(g,y,weights)
            # The paper restarts within weights at the opening of each subperiod.
            # The foreign exposure exercise holds the opening mix fixed across both.
            split_weights = np.stack([p[1].loc[split].to_numpy() for p in panel.values()])
            paper_parts = weights*G[pre].mean(axis=0)-split_weights*G[post].mean(axis=0)
            paper_within = paper_parts.sum(axis=1)
            wcheck = estimate(g,y,mean_w)[0]
            med_foreign = np.stack([np.median(np.delete(g[0],i,axis=0),axis=0) for i in range(len(codes))])
            median_pred = (med_foreign*weights).sum(axis=1)
            mask = y[0]>0
            within_share = float(np.median(fixed[0,mask]/y[0,mask])) if mask.any() else np.nan
            summaries.append(dict(**info,**{k:v.item() for k,v in result.items()},**held_out_halves(g[0],y[0],weights),
                                  mean_weight_gain_pp=wcheck['gain_pp'].item(),
                                  median_donor_rmse=np.sqrt(np.mean((median_pred-y[0])**2)),
                                  slowers=int(mask.sum()),majority_fixed=int(sum(fixed[0,mask]>y[0,mask]/2)),
                                  majority_period_weights=int(sum(paper_within[mask]>y[0,mask]/2)),
                                  median_period_share=np.median(paper_within[mask]/y[0,mask]) if mask.any() else np.nan,
                                  median_fixed_share=within_share))
            for j,c in enumerate(codes):
                countries.append(dict(**info,country=c,actual=y[0,j],predicted=pred[0,j],fixed=fixed[0,j],
                                      within_period_weights=paper_within[j],peer_mean=naive[0,j],median_donor=median_pred[j],rank=rank[0,j],
                                      residual=y[0,j]-pred[0,j]))
            for i,label in enumerate(labels):
                ind=g[0,:,i]; part=weights[:,i]*ind
                industries.append(dict(**info,industry=label,slowing=int((ind>0).sum()),
                                       mean_pp=ind.mean(),median_pp=np.median(ind),mean_weight=weights[:,i].mean(),
                                       mean_fixed_contribution=part.mean(),p25=np.quantile(ind,.25),p75=np.quantile(ind,.75)))
                if split in [2000,2004] and not omit:
                    for j,c in enumerate(codes):
                        country_industries.append(dict(**info,country=c,industry=label,opening_share=weights[j,i],
                            slowdown=ind[j],foreign_slowdown=foreign[0,j,i],contribution=part[j],period_contribution=paper_parts[j,i],
                            foreign_contribution=weights[j,i]*foreign[0,j,i]))
            if split not in HEADLINES or omit or draws==0: continue
            for length in ([2,3,4] if name in ['market11','market20','manufacturing10'] else [3]):
                rng = np.random.default_rng(20261207+split+length)
                a=blocks(pre.sum(),draws,length,rng); b=blocks(post.sum(),draws,length,rng)
                # Frequency matrices avoid copying a large block of annual observations per draw.
                def coefficients(indices,n):
                    return (indices[:,:,None]==np.arange(n)).mean(axis=1)
                ca,cb=coefficients(a,pre.sum()),coefficients(b,post.sum())
                def boot(x):
                    return np.tensordot(ca,x[pre],axes=1)-np.tensordot(cb,x[post],axes=1)
                draws_result,_=estimate(boot(G),boot(Y),weights)
                for field,vals in draws_result.items():
                    low,high=np.quantile(vals,[.025,.975])
                    sampling.append(dict(**info,block=length,statistic=field,estimate=result[field].item(),
                                         low=low,high=high,draws=draws))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=EXTENSION/'results/industry_detail')
    parser.add_argument('--draws',type=int,default=999)
    args=parser.parse_args()
    if args.draws<0: parser.error('draws must be nonnegative')
    dest=args.output; dest.mkdir(parents=True,exist_ok=True)
    sums,rows,inds,intervals,details=[],[],[],[],[]
    recovery = []
    matched = {}
    for name,panel,measure in build_samples():
        print(f'{name}: {len(panel)} countries',flush=True)
        investigate(name,panel,measure,args.draws,sums,rows,inds,intervals,details)
        recovery.extend(recovery_windows(name,panel,measure))
        if name in ['market20','market20_coarse','market11','market21',
                    'vintage2019','vintage2023_matched_dates','hours_market_eu']:
            matched[name]=panel
    # Comparing sources on identical countries and years separates vintage effects from coverage.
    for left,right in [('vintage2019','vintage2023_matched_dates'),('market11','hours_market_eu')]:
        keep=matched[left].keys() & matched[right].keys()
        for key in (left,right):
            investigate(key+'_same_countries',{c:p for c,p in matched[key].items() if c in keep},
                        'VA per hour' if key=='hours_market_eu' else 'TFP',args.draws,sums,rows,inds,intervals,details)
    coarse,fine=matched['market20_coarse'],matched['market20']
    assert coarse.keys()==fine.keys()
    for c in fine:
        # Changes in nesting can slightly affect aggregate chain indexes.
        np.testing.assert_allclose(fine[c][1].loc[:,[g for g in fine[c][1] if g in MFG]].sum(axis=1),coarse[c][1]['C'])
    s,r = pd.DataFrame(sums),pd.DataFrame(rows)
    benchmark=pd.read_csv(EXTENSION/'results/comparison.csv').query("scope=='pooled11'").copy()
    from international_industries import ISO
    from international_comparison import load_klems, INPUT
    _,names=load_klems(INPUT/'productivity-klems-basic.csv.gz')
    cn={n:ISO[c] for c,n in names.items()}; cn.update({'Canada':'CAN','United States':'USA','Australia':'AUS','Mexico':'MEX'})
    benchmark['country']=benchmark.country.map(cn)
    check=r.query("sample=='market11' and not omit_crisis and split in [2000,2004]").merge(benchmark,on=['country','split'],validate='one_to_one')
    assert len(check)==28
    np.testing.assert_allclose(check.actual,check.total_drop,atol=1e-10)
    np.testing.assert_allclose(check.within_period_weights,check.productivity_drop,atol=1e-10)
    assert not r.duplicated(['sample','country','split','omit_crisis']).any()
    for file,table in [('summary',s),('countries',r),('industries',pd.DataFrame(inds)),
                       ('intervals',pd.DataFrame(intervals)),('coverage',pd.DataFrame(COVER)),
                       ('country_industries',pd.DataFrame(details)),('recovery_windows',pd.DataFrame(recovery))]:
        table.to_csv(dest/(file+'.csv'),index=False)


if __name__=='__main__':
    main()
