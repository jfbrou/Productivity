"""Match seven European Community Innovation Survey waves to manufacturing branches."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from equipment_mechanisms_data import OUT, KEY, DIVISIONS, ISO
from equipment_mechanisms import group_sample, gap_by_country, period, EARLY, LATE
from international_mechanisms import fit, validate

# Eight comparable branches across NACE revisions. Publishing, repair and furniture change boundaries.
OLD = {'C10-C12':['DA15','DA16'],'C13-C15':['DB17','DB18','DC19'],'C20-C21':['DG24'],
       'C22-C23':['DH25','DI26'],'C24-C25':['DJ27','DJ28'],'C26-C27':['DL30','DL31','DL32','DL33'],
       'C28':['DK29'],'C29-C30':['DM34','DM35']}
OLD_GROUP = {'C10-C12':'DA','C13-C15':'DB_DC','C24-C25':'DJ','C26-C27':'DL','C29-C30':'DM'}
ITEMS = {'NEWMAR_TURN':'market','NEWFRM_TURN':'firm','UNGETURN':'unchanged',
         'PRD_NEW_MKT':'market','PRD_NEW_ENT':'firm','SAME':'unchanged'}


def read_wave(path,wave):
    raw=json.loads(path.read_text())
    cats=[{v:k for k,v in raw['dimension'][key]['category']['index'].items()} for key in raw['id']]
    records=[]
    for k,value in raw['value'].items():
        d=dict(zip(raw['id'],(cat[j] for cat,j in zip(cats,np.unravel_index(int(k),raw['size']),strict=True)),strict=True))
        if d['geo'] not in ISO: continue
        if 'type_inn' in d: assert d['type_inn']==('INNOACT' if wave<=6 else 'INPDT')
        item=ITEMS[d.get('innovat',d.get('indic_in'))]
        if value>=0: records.append((ISO[d['geo']],d.get('nace_r1',d.get('nace_r2')),item,value))
    r=pd.DataFrame(records,columns=['country','code','item','turnover']).pivot(index=['country','code'],columns='item',values='turnover')
    parts=[]
    for c,g in r.groupby('country'):
        g=g.droplevel('country').dropna()
        for branch,old in OLD.items():
            codes=old if wave<=5 else ['C'+str(k) for k in DIVISIONS[branch]]
            aggregate=OLD_GROUP.get(branch,branch) if wave<=5 else branch
            if aggregate in g.index: v=g.loc[aggregate]
            elif set(codes)<=set(g.index): v=g.loc[codes].sum()
            else: continue
            if v.sum()==0 or v.market+v.firm==0: continue
            parts.append(dict(country=c,industry=branch,year=1996+2*wave,
                              new_market=100*v.market/v.sum(),new_product=100*(v.market+v.firm)/v.sum(),
                              market_share_new=100*v.market/(v.market+v.firm)))
    return pd.DataFrame(parts)


def run(out):
    panel=pd.read_csv(out/'annual_evidence.csv.gz')
    data=pd.concat([read_wave(out/f'cis{i}.json',i) for i in range(4,11)])
    assert not data.duplicated([*KEY,'year']).any()
    data.to_csv(out/'innovation_surveys.csv',index=False)
    series=['new_market','new_product','market_share_new']
    common=data[data.year.isin([2006,2008,2010,2016])].groupby(KEY).year.nunique()
    common=common[common==4].index
    summary=[]
    for a,b in [(2004,2016),(2006,2016),(2008,2016),(2010,2016),(2006,2010),(2008,2012)]:
        v=data[data.year==a].set_index(KEY)[series].join(data[data.year==b].set_index(KEY)[series],lsuffix='_a',rsuffix='_b').dropna().reset_index()
        for cohort,eligible in [('survey_economies',v),('TFP_economies',v[v.country.isin(panel.country)]),
                                ('fixed_TFP_cells',v[v.country.isin(panel.country)&v.set_index(KEY).index.isin(common)])]:
            for case in ['all','without electrical']:
                z=group_sample(eligible,case)
                if z.empty: continue
                contrasts=gap_by_country(z,[s+suffix for s in series for suffix in ['_a','_b']])
                for s in series:
                    dif=contrasts[s+'_b']-contrasts[s+'_a']
                    summary.append(dict(start=a,end=b,cohort=cohort,case=case,variable=s,countries=len(dif),cells=len(z),
                                        early=contrasts[s+'_a'].mean(),late=contrasts[s+'_b'].mean(),change=dif.mean(),negative=(dif<0).sum()))
    pd.DataFrame(summary).to_csv(out/'innovation_survey_contrasts.csv',index=False)
    target=(period(panel,['tfp'],EARLY)-period(panel,['tfp'],LATE)).tfp.rename('slow')
    rows=[]
    for a,b in [(2006,2010),(2008,2012),(2006,2016)]:
        v=(data[data.year==a].set_index(KEY)[series]-data[data.year==b].set_index(KEY)[series]).join(target).reset_index()
        for s in series:
            for result in fit(v,'slow',[s]):
                rows.append(dict(start=a,end=b,**result,heldout_mse_gain=validate(v,'slow',[s])['heldout_mse_gain']))
    pd.DataFrame(rows).to_csv(out/'innovation_survey_predictions.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
