"""Balanced country/industry panels for the international slowdown tests."""
import numpy as np
import pandas as pd

from additional_countries import EXTENSION, pooled_group
from additional_country_inputs import (ASIA_SHEETS, AU_GROUPS, MX_GROUPS, asian_workbook,
                                      australian, mexican)
from europe_industries import NORTH_TO_EU
from industry_accounts import prepare_scope
from international_comparison import (FIELDS, INPUT, NAMES, load_klems,
                                      make_panel, national_raw)
from international_industries import ISO, POOLED

INPUTS = EXTENSION / 'industry_detail_inputs'
MFG = ['C10-C12','C13-C15','C16-C18','C19','C20-C21','C22-C23',
       'C24-C25','C26-C27','C28','C29-C30','C31-C33']
NA_MFG = ['311 312','313 314 315 316','321 322 323','324','325','326 327',
          '331 332','334 335','333','336','337 339']
MODERN_MFG = dict(zip(MFG, NA_MFG, strict=True))
OLD = ['food','textiles','woodpaper','chemicals','rubber_minerals','metals',
       'machinery','electrical','transport_equipment']
OLD_KLEMS = ['D15_D16','D17_D19','D20 D21_D22','D24','D25 D26','D27_D28',
             'D29','D30_D33','D34_D35']
MULTI = {'C20-C21':('C20','C21'), 'C26-C27':('C26','C27'), 'J+M+N':('J','M-N'),
         'K+L':('K','L')}
BROAD = list(POOLED)
COVER = []


def options(groups):
    """Each alternative is one disjoint, complete source partition of a group."""
    return {g:[tuple(s.split()) for s in v] for g,v in groups.items()}


def reverse_groups(mapping):
    groups = {}
    for source, group in mapping.items():
        groups.setdefault(group, []).append(str(source))
    return {g:[tuple(s)] for g,s in groups.items()}


def eu_options():
    groups = set(BROAD + MFG + ('C20 C21 C26 C27 G45 G46 G47 H49 H50 H51 H52 H53 '
                               'J58-J60 J61 J62-J63 K L M M-N N O P Q Q86 Q87-Q88 R S').split())
    result = {g:[(g,)] for g in groups}
    for g, parts in MULTI.items():
        result[g].append(parts)
    result['J+M+N'].append(('J','M','N'))
    for g in ['D-E','R-S','M-N']:
        result[g].append(tuple(g.split('-')))
    return result


def national_options(mapping):
    broad = reverse_groups({s:pooled_group(NORTH_TO_EU[g]) for s,g in mapping.items()})
    # The bilateral definitions already pool several NAICS source industries.
    combined = dict(MODERN_MFG, **{'C10-C12':'311-312','C13-C15':'313-314 315-316'})
    for g, members in combined.items():
        broad[g] = [tuple(s for s,b in mapping.items() if b in members.split())]
    return broad


def modern_sources():
    data, _ = load_klems(INPUT/'productivity-klems-basic.csv.gz')
    src = {}
    for code, iso in ISO.items():
        if iso != 'USA':
            raw = data.loc[code].reset_index().rename(columns={'nace_r2_code':'source'})
            src[iso] = raw, eu_options()
    for country, iso in [('Canada','CAN'),('United States','USA')]:
        raw, cross = national_raw(country)
        src[iso] = raw, national_options(cross)
    src['AUS'] = australian(EXTENSION), reverse_groups({k:pooled_group(g) for k,g in AU_GROUPS.items()})
    # For SCIAN 336 the published intermediate contributions fail the source-reader check.
    mx_codes = [c for codes in NA_MFG for c in codes.split() if c != '336']
    mx = mexican(EXTENSION, [*MX_GROUPS,*mx_codes])
    groups = reverse_groups({k:pooled_group(g) for k,g in MX_GROUPS.items()})
    groups.update(options({k:[v] for k,v in MODERN_MFG.items()}))
    src['MEX'] = mx, groups
    return src


def vintage_2019():
    def read(file, columns):
        d = pd.read_csv(INPUTS/file, low_memory=False)
        years = [str(y) for y in range(1995,2018)]
        d = d[d['var'].isin(columns) & d.country.isin(ISO)]
        d = d.melt(id_vars=['country','code','var'],value_vars=years,var_name='year')
        d['year'] = d.year.astype(int)
        d['code'] = d.code.str.replace('_','-',regex=False)
        return d.pivot(index=['country','code','year'],columns='var',values='value').rename(columns=columns)
    f = read('euklems_2019.csv.gz', {k:v for k,v in FIELDS.items() if k not in ['VA_CP','VA_Q']})
    n = read('national_2019.csv.gz', {'VA':'va','VA_Q':'real_va'})
    both = f.join(n).reset_index().rename(columns={'code':'source'})
    return {ISO[c]:(d,eu_options()) for c,d in both.groupby('country')}


def china():
    x = pd.ExcelFile(INPUTS/'china_cip4.xlsx')
    def series(sheet):
        a = x.parse(sheet,header=2).iloc[1:38].set_index('Industry')
        assert len(a)==37 and a.index.is_unique
        a = a.loc[:,[c for c in a if isinstance(c,int)]]
        return a.T.rename_axis('year').astype(float)
    # The first blocks of the K/L input sheets are levels. CIP reports log growth as a fraction.
    va, kg, lg = series('Nominal VA'), series('KC'), series('LC')
    y, k, l = series('g(VA)'), series('g(K-input)'), series('g(L-input)')
    official = series('TFP(VA basis)')
    residual = y - sum(series(s) for s in ['Cv(K-stock)','Cv(K-quality)','Cv(hours)','Cv(L-quality)'])
    np.testing.assert_allclose(residual.iloc[1:], official.iloc[1:], atol=1e-7)
    sk = kg/(kg+lg); mid=(sk+sk.shift())/2
    residual = y - mid*np.log(k).diff() - (1-mid)*np.log(l).diff()
    np.testing.assert_allclose(residual.iloc[1:],official.iloc[1:],atol=1e-6)
    real = np.exp(y.fillna(0).cumsum())
    return pd.DataFrame({name:v.stack() for name,v in dict(va=va,capital_cost=kg,labor_cost=lg,
                        real_va=real,capital=k,labor=l).items()}).rename_axis(['year','source']).reset_index()


def historical_sources():
    f = {'VA':'va','VA_QI':'real_va','LAB':'labor_cost','CAP':'capital_cost','LAB_QI':'labor','CAP_QI':'capital'}
    d = pd.read_csv(INPUTS/'euklems_2011.csv.gz')
    d = d[d['var'].isin(f) & d.iso3.str.fullmatch('[A-Z]{3}') & ~d.iso3.isin(['EUU'])]
    d = d.pivot(index=['iso3','isic3','year'],columns='var',values='value').rename(columns=f).reset_index()
    cross = options({g:[s] for g,s in zip(OLD,OLD_KLEMS,strict=True)})
    src = {c:(p.rename(columns={'isic3':'source'}),cross) for c,p in d.groupby('iso3')}
    kr_codes = ['15t16','17t19','20 21t22','24','25 26','27t28','29','30t33','34t35']
    src['KOR'] = (asian_workbook(EXTENSION/'korea.xlsx',ASIA_SHEETS,1),
                  options({g:[s] for g,s in zip(OLD,kr_codes,strict=True)}))
    rus = pd.read_excel(EXTENSION/'russia.xlsx','DATA',dtype={'code':str})
    rus = rus[rus.Variable.isin(ASIA_SHEETS)].melt(id_vars=['code','Variable'],
                value_vars=[f'_{y}' for y in range(1995,2017)],var_name='year')
    rus.year = rus.year.str[1:].astype(int)
    rus = rus.pivot(index=['code','year'],columns='Variable',values='value').rename(columns=ASIA_SHEETS)
    rc = kr_codes.copy(); rc[1]='17t18 19'
    src['RUS'] = rus.rename_axis(['source','year']).reset_index(), options(dict(zip(OLD,[[s] for s in rc])))
    ind = asian_workbook(EXTENSION/'india.xlsx',{'VA_current price':'va','VA_constant price':'real_va',
                         'CAP_service':'capital','LAB_Input':'labor','LAB_share_VA':'sl','CAP_share_VA':'sk'},0,fiscal=True)
    ind['capital_cost'] = ind.va*ind.sk; ind['labor_cost'] = ind.va*ind.sl
    src['IND'] = ind,options(dict(zip(OLD,[[s] for s in ['3','4','5 6','8','9 10','11','12','13','14']])))
    cc = ['F&B TBC','TEX WEA LEA','W&F P&P','CHE','R&P BUI','MET MEP','MCH','ELE ICT INS','TRS']
    src['CHN'] = china(),options(dict(zip(OLD,[[s] for s in cc])))
    return src


def lp_sources():
    n = pd.read_csv(INPUTS/'intanprod_national.csv.gz').rename(columns={'VA_CP':'va','VA_Q':'real_va',
                                        'H_EMP':'hours','EMP':'persons','nace_r2_code':'source'})
    opts = eu_options()
    opts['G+I'] = [('G','I')]
    return {ISO[c]:(v,opts) for c,v in n[n.geo_code.isin(ISO)].groupby('geo_code')}


def transformation_sources(transition=False):
    """Two independently published GGDC releases use the same 12 ISIC Rev. 4 sectors."""
    if transition:
        raw = pd.read_excel(INPUTS/'prod-etd_transition.xlsx', 'ETD_TE')
        raw['cnt'] = raw.cnt.replace({'TAJ':'TJK'})
        names = ['Trade','Transport','Business','Finance','Realestate','Government','Other']
    else:
        raw = pd.read_excel(INPUTS/'prod-etd_2023.xlsx', 'Data')
        names = ['Trade services','Transport services','Business services','Financial services',
                 'Real estate','Government services','Other services']
    labels = ['Agriculture','Mining','Manufacturing','Utilities','Construction'] + names
    codes = ['A','B','C','D-E','F','G+I','H','J+M+N','K','L','O+P+Q','R-U']
    raw = raw.rename(columns=dict(zip(labels,codes,strict=True)))
    d = raw.melt(id_vars=['cnt','year','var'],value_vars=codes,var_name='source')
    d = d.pivot(index=['cnt','year','source'],columns='var',values='value').reset_index()
    d = d.rename(columns={'VA':'va','VA_Q15':'real_va','EMP':'persons'})
    return {c:(p,{g:[(g,)] for g in codes}) for c,p in d.groupby('cnt')}


def stan_sources():
    fields = ['REF_AREA','ACTIVITY','MEASURE','PRICE_BASE','UNIT_MEASURE','TIME_PERIOD','OBS_VALUE','UNIT_MULT']
    df = pd.concat([pd.read_csv(INPUTS/f'stan_2025_{i}.csv.gz',usecols=fields) for i in range(4)])
    keys = {('B1G','L','XDC'):'real_va',('B1G','V','XDC'):'va',
            ('EMP','_Z','PS'):'persons',('EMP','_Z','H'):'hours'}
    df['field'] = [keys.get(k) for k in zip(df.MEASURE,df.PRICE_BASE,df.UNIT_MEASURE)]
    df['level'] = df.OBS_VALUE*10.**df.UNIT_MULT
    df = df.dropna(subset=['field']).pivot(index=['REF_AREA','ACTIVITY','TIME_PERIOD'],columns='field',values='level')
    df = df.rename_axis(['country','source','year']).reset_index()
    opts = {c:[(c,)] for c in df.source.unique()}
    opts.update(options({'D-E':['D_E','D E'],'G+I':['G I'],'J+M+N':['J M_N','J M N'],
                         'K+L':['K L'],'R-S':['R S'],'C10-C12':['C10T12','C10_11 C12','C10 C11 C12'],
                         'C13-C15':['C13T15','C13_14 C15','C13 C14 C15'],
                         'C16-C18':['C16T18','C16 C17 C18'],'C20-C21':['C20_21','C20 C21'],
                         'C22-C23':['C22_23','C22 C23'],'C24-C25':['C24_25','C24 C25'],
                         'C26-C27':['C26_27','C26 C27'],'C29-C30':['C29_30','C29 C30'],
                         'C31-C33':['C31T33','C31_32 C33']}))
    return {c:(d,opts) for c,d in df.groupby('country')}


def wiod_sources():
    d = pd.read_excel(INPUTS/'wiod_sea_2014.xlsx','DATA',dtype={'Code':str})
    variables = {'VA':'va','VA_QI':'real_va','EMP':'persons','H_EMP':'hours'}
    d = d[d.Variable.isin(variables)].melt(id_vars=['Country','Variable','Code'],
                       value_vars=[f'_{y}' for y in range(1995,2012)],var_name='year')
    d.year = d.year.str[1:].astype(int)
    d['value'] = pd.to_numeric(d.value,errors='coerce')
    d = d.pivot(index=['Country','Code','year'],columns='Variable',values='value').rename(columns=variables).reset_index()
    ids = ['AtB','C','15t16','17t18','19','20','21t22','23','24','25','26','27t28','29',
           '30t33','34t35','36t37','E','F','50','51','52','H','60','61','62','63','64','J','70','71t74','O']
    groups = {s:[(s,)] for s in ids}
    groups['textiles']=[('17t18','19')]
    groups['transport']=[('60','61','62','63')]
    return {c:(p.rename(columns={'Code':'source'}),groups) for c,p in d.groupby('Country')}


def balanced(sources, groups, start, end, sample, labour=None, collapse=None, *, with_output=False):
    """Reject an incomplete country as a unit; use one source partition throughout."""
    datasets = {}
    cols = ['va','real_va',labour] if labour else NAMES
    for iso,(raw,opts) in sorted(sources.items()):
        raw = raw[raw.year.between(start,end)].copy().sort_values(['source','year'])
        assert not raw.duplicated(['source','year']).any()
        valid = (np.isfinite(raw[cols]) & (raw[cols]>0)).all(axis=1)
        valid = set(raw[valid].groupby('source').size().loc[lambda x:x==end-start+1].index)
        mapping, missing = {}, []
        for g in groups:
            match = next((members for members in opts.get(g,[]) if members and set(members)<=valid),None)
            if match is None:
                missing.append(g)
            else:
                if set(match) & mapping.keys(): raise ValueError(f'Overlapping partition for {sample}/{iso}')
                mapping.update(dict.fromkeys(match, (collapse or {}).get(g,g)))
        COVER.append(dict(sample=sample,country=iso,opening=start,end=end,missing=' '.join(missing),
                          included=not missing))
        if missing: continue
        if labour:
            r = raw[raw.source.isin(mapping)].copy()
            r['group'] = r.source.map(mapping)
            tot = r.groupby(['group','year'])[['va',labour]].sum()
            share = r.va/r.groupby(['group','year']).va.transform('sum')
            within = (share+share.groupby(r.source).shift())/2
            dlog = np.log(r.real_va).groupby(r.source).diff()
            tot['output_g'] = (within*dlog).groupby([r.group,r.year]).sum(min_count=1)
            tot['g'] = 100*(tot.output_g - np.log(tot[labour]).groupby(level=0).diff())
            p = tot.reset_index().rename(columns={'group':'naics'})
            s = p.va/p.groupby('year').va.transform('sum')
            dy = ((s+s.groupby(p.naics).shift())/2*p.output_g).groupby(p.year).sum(min_count=1)
            actual = 100*(dy-np.log(p.groupby('year')[labour].sum()).diff())
        else:
            p = prepare_scope(make_panel(raw,mapping,start,end),'',set())
            p['g'] = 100*p.tfp_growth
            actual = 100*(p.b*p.tfp_growth+p.capital_adjustment+p.labor_adjustment).groupby(p.year).sum(min_count=1)
        levels = p.pivot(index='year',columns='naics',values='va')
        weights = levels.div(levels.sum(axis=1),axis=0)
        growth = p.pivot(index='year',columns='naics',values='g').loc[start+1:end]
        assert growth.shape==(end-start,len(set(mapping.values()))) and np.isfinite(growth).all().all()
        datasets[iso] = (growth, weights, actual.loc[start+1:end])
        if with_output:
            quantity = 'output_g' if labour else 'real_va_growth'
            output = 100*p.pivot(index='year',columns='naics',values=quantity).loc[start+1:end]
            datasets[iso] += (output,)
    return datasets
