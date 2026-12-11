"""Plot equipment-producer TFP growth and the source of the investment-basket slowdown."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from international_growth_data import OUT
from international_growth_patterns import EQUIPMENT

ROOT=Path(__file__).resolve().parents[1]


def plot(out):
    p=pd.read_csv(out/'annual.csv.gz').query('sample=="manufacturing"').copy()
    p['equipment']=p.industry.isin(EQUIPMENT)
    annual=p.groupby(['year','equipment']).tfp.mean().unstack()
    rolling=annual.rolling(3).mean().dropna()
    gap=pd.read_csv(out/'basket_differences.csv').query(
        'sample=="manufacturing" and year==1995 and window=="main" and basket=="investment"').set_index('destination')
    countries=['USA','CAN','DEU','JPN']
    labels=['United States','Canada','Germany','Japan']
    blue,green,grey='#002855','#007c61','#53636c'
    with plt.rc_context({'font.family':'serif','font.serif':['Palatino','DejaVu Serif'],
                         'font.size':10,'pdf.fonttype':42}):
        fig,(left,right)=plt.subplots(1,2,figsize=(10.6,4.7),gridspec_kw={'width_ratios':[1.25,1]})
        fig.subplots_adjust(left=.075,right=.975,top=.8,bottom=.26,wspace=.45)
        left.axhline(0,color='#aaaaaa',lw=.8)
        for flag,name,style,col in [(True,'Equipment','-',blue),(False,'Other manufacturing','--',green)]:
            left.plot(rolling.index,rolling[flag],style,color=col,lw=2,label=name)
        left.set_title('Productivity at equipment producers',loc='left',y=1.14,size=14,color=blue)
        left.text(0,1.055,'Annual TFP growth, trailing three-year mean (%)',transform=left.transAxes,color=grey)
        left.set_xlim(1998,2019)
        left.set_xticks([1998,2003,2008,2013,2019])
        left.legend(frameon=False,loc='upper right',fontsize=9)
        right.set_title('Who supplied the slowdown?',loc='left',y=1.14,size=14,color=blue)
        right.text(0,1.055,'Investment minus household consumption (pp/year)',transform=right.transAxes,color=grey)
        g=gap.loc[countries]
        dom=g.gap-g.foreign_gap
        y=np.arange(len(g))
        right.barh(y,dom,.50,color=blue,label='Domestic suppliers')
        right.barh(y,g.foreign_gap,.50,left=dom,color=green,label='Foreign suppliers')
        for i,value in enumerate(g.gap):
            right.text(value+.015,i,f'{value:.2f}',va='center',fontsize=9)
        right.set_xlim(0,.91)
        right.set_yticks(y,labels)
        right.set_ylim(3.8,-.6)
        right.legend(frameon=False,loc='lower center',bbox_to_anchor=(.53,-.25),ncol=2,
                     handlelength=1,fontsize=9,columnspacing=.9)
        for ax in (left,right):
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(length=3)
        fig.text(.075,.085,'Left: 11 countries, equal weights across countries and within each group. Equipment includes electrical, machinery and transport.',fontsize=8,color=grey)
        fig.text(.075,.048,'Right: contributions of ten manufacturing branches in eight supplier economies, 1997–2004 versus 2012–19, using 1995 OECD supply chains.',fontsize=8,color=grey)
        for ext in ['pdf','png']:
            fig.savefig(ROOT/'figures'/f'international_equipment_patterns.{ext}',dpi=210,transparent=(ext=='pdf'))
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    plot(parser.parse_args().output)
