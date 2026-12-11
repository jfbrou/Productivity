"""Calibrate increasing returns and test how strongly foreign investment shifts move real inputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

from equipment_mechanisms_data import OUT, PREVIOUS, KEY
from equipment_mechanisms import EQUIPMENT
from international_growth_patterns import wdi_logs


def exposure():
    spending=pd.read_csv(PREVIOUS/'initial_spending.csv.gz').query('year==1995').set_index('destination').investment
    output=pd.read_csv(PREVIOUS/'investment_use.csv.gz').query('sample=="manufacturing" and year==1995').set_index(KEY).output
    use=pd.read_csv(PREVIOUS/'final_demand_weights.csv.gz').query('sample=="manufacturing" and use=="investment" and year==1995 and country!=destination').copy()
    use['share']=use.domar*use.destination.map(spending)/use.set_index(KEY).index.map(output)
    weights=use.pivot(index=KEY,columns='destination',values='share').fillna(0)
    real=wdi_logs(PREVIOUS/'wdi_prices.json')['NE.GDI.FTOT.KN']
    growth=100*real.groupby('destination').diff().unstack('year').loc[:,1996:2019].dropna()
    dest=weights.columns.intersection(growth.index)
    return (weights[dest] @ growth.loc[dest]).rename_axis(columns='year').stack().rename('foreign_demand')


def within(d,cols):
    """Orthogonal removal of the three pairwise fixed effects in a balanced 3-D panel."""
    g=d[cols]
    assert len(d)==d.country.nunique()*d.industry.nunique()*d.year.nunique()
    residual=g-g.mean()
    for key in ['country','industry','year']:
        residual=residual+g.groupby(d[key]).transform('mean')
    for a,b in [('country','industry'),('country','year'),('industry','year')]:
        residual=residual-g.groupby([d[a],d[b]]).transform('mean')
    assert residual.groupby([d.country,d.year]).mean().abs().max().max()<1e-8
    return residual


def run(out):
    results=pd.read_csv(out/'group_comparisons.csv').query('test=="accounts"')
    g=results.pivot(index=['period','case'],columns='variable',values='change').reset_index()
    g['input_change']=g.go-g.go_tfp
    close=g.filter(like='_quantity_contribution').sum(axis=1)
    np.testing.assert_allclose(g.input_change,close,atol=1e-9)
    g['required_returns']=1+g.go_tfp/g.input_change
    g['residual_if_returns_1_1']=g.go_tfp-.1*g.input_change
    g['residual_if_returns_1_2']=g.go_tfp-.2*g.input_change
    g.to_csv(out/'scale_counterfactual.csv',index=False)
    target=g.query('period=="quieter_windows" and case=="all"').required_returns.item()
    panel=pd.read_csv(out/'annual_evidence.csv.gz').dropna(subset='go').merge(exposure(),on=KEY+['year'],validate='one_to_one')
    panel['inputs']=panel.go-panel.go_tfp
    estimates=[]
    for label,data in [('manufacturing',panel),('equipment',panel[panel.industry.isin(EQUIPMENT)])]:
        for start,end in [(1997,2007),(1997,2019),(2008,2019)]:
            d=data[data.year.between(start,end)]
            nc,ni,nt=d.country.nunique(),d.industry.nunique(),d.year.nunique()
            df=len(d)-(nc*ni+nc*nt+ni*nt-nc-ni-nt+1)-1
            z=within(d,['inputs','go','foreign_demand'])
            def slope(y):
                x=z.foreign_demand
                b=x.dot(y)/x.dot(x)
                scores=(x*(y-b*x)).groupby(d.country).sum()
                se=np.sqrt(scores.dot(scores)/x.dot(x)**2*nc/(nc-1)*(len(x)-1)/df)
                return b,se
            first,se=slope(z.inputs)
            rf,_=slope(z.go)
            row=dict(sample=label,start=start,end=end,countries=nc,cells=len(d),first_stage=first,
                     first_stage_se=se,first_stage_F=(first/se)**2,implied_returns=rf/first)
            for desc,gamma in [('constant',1),('required',target)]:
                ar,err=slope(z.go-gamma*z.inputs)
                row['p_'+desc]=2*t.sf(abs(ar/err),nc-1)
            estimates.append(row)
    pd.DataFrame(estimates).to_csv(out/'foreign_demand_scale_test.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
