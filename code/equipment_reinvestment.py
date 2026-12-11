"""Test whether slower turnover of producers' own machinery predicts subsequent industry TFP."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

from equipment_mechanisms_data import OUT, ISO, KEY
from equipment_mechanisms import EARLY, LATE, EQUIPMENT, period, group_sample, gap_by_country

BLOCKS=[(1997,2000),(2001,2004),(2005,2007),(2008,2011),(2012,2015),(2016,2019)]


def estimate(z,x,y,pair_fe):
    cp=z.country+'_'+z.block.astype(str)
    ip=z.industry+'_'+z.block.astype(str)
    groups=[cp,ip]
    if pair_fe: groups.append(z.country+'_'+z.industry)
    A=pd.concat([pd.get_dummies(s,dtype=float) for s in groups],axis=1).to_numpy()
    vals=z[[x,y]].to_numpy()
    coefficients,_,rank,_=np.linalg.lstsq(A,vals,rcond=None)
    xx,yy=(vals-A@coefficients).T
    beta=xx.dot(yy)/xx.dot(xx)
    u=yy-beta*xx
    score=pd.Series(xx*u).groupby(z.country.to_numpy()).sum()
    n,g=len(z),len(score)
    se=np.sqrt(score.dot(score)*g/(g-1)*(n-1)/(n-rank-1))/xx.dot(xx)
    width=t.ppf(.975,g-1)*se
    return dict(beta=beta,low=beta-width,high=beta+width,countries=g,observations=n,
                partial_r2=1-u.dot(u)/yy.dot(yy))


def run(out):
    annual=pd.read_csv(out/'annual_evidence.csv.gz')
    cols=['geo_code','nace_r2_code','year','Iq_OMach','Kq_OMach','Iq_RD','Kq_RD']
    data=pd.read_csv(out/'capital.csv.gz',usecols=cols).sort_values(cols[:3])
    for asset in ['OMach','RD']:
        lag=data.groupby(cols[:2])['Kq_'+asset].shift()
        consecutive=data.groupby(cols[:2]).year.diff().eq(1)
        data[asset]=100*data['Iq_'+asset].where(data['Iq_'+asset]>=0)/lag.where((lag>0)&consecutive)
    data['country']=data.geo_code.map(ISO)
    rates=annual.merge(data.rename(columns={'nace_r2_code':'industry'})[KEY+['year','OMach','RD']].dropna(subset='country'),
                       on=KEY+['year'],validate='one_to_one')
    rows,descriptive=[],[]
    for term in ['OMach','RD']:
        desc=(period(rates,[term,'tfp'],LATE)-period(rates,[term,'tfp'],EARLY)).dropna()
        descriptive.append(gap_by_country(group_sample(desc.reset_index()),[term,'tfp']).reset_index().rename(columns={term:'rate_change'}).assign(asset=term))
        blocks=pd.concat([period(rates,[term,'tfp'],b).reset_index().assign(block=j) for j,b in enumerate(BLOCKS)])
        blocks=blocks.dropna().groupby(KEY).filter(lambda g:len(g)==len(BLOCKS)).sort_values(KEY+['block'])
        for v in [term,'tfp']: blocks[v+'_next']=blocks.groupby(KEY)[v].shift(-1)
        for label,d in [('manufacturing',blocks),('equipment',blocks[blocks.industry.isin(EQUIPMENT)])]:
            for timing,x,y in [('current',term,'tfp'),('forward',term,'tfp_next'),('reverse','tfp',term+'_next')]:
                tested=d.dropna(subset=[x,y])
                for fe in [False,True]:
                    rows.append(dict(sample=label,asset=term,timing=timing,pair_fe=fe,**estimate(tested,x,y,fe)))
    pd.DataFrame(rows).to_csv(out/'reinvestment_predictions.csv',index=False)
    pd.concat(descriptive).to_csv(out/'reinvestment_gaps.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
