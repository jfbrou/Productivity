"""Plot held-out country comparisons and manufacturing slowdown medians."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'data/additional_growth_accounts/results/industry_detail'
MFG_NAMES = {'C10-C12':'Food, beverages, tobacco', 'C13-C15':'Textiles, clothing, leather',
             'C16-C18':'Wood, paper, printing', 'C20-C21':'Chemicals, pharmaceuticals',
             'C22-C23':'Rubber, plastics, minerals', 'C24-C25':'Metals',
             'C26-C27':'Electronics, electrical equipment', 'C28':'Machinery',
             'C29-C30':'Transport equipment', 'C31-C33':'Furniture, other manufacturing¹'}


def main():
    countries = pd.read_csv(RESULTS/'countries.csv')
    country = countries.query('sample=="market11" and split==2004 and not omit_crisis').sort_values('actual')
    industries = pd.read_csv(RESULTS/'industries.csv')
    median = industries.query('sample=="manufacturing10" and not omit_crisis').pivot(
        index='industry',columns='split',values='median_pp').sort_values(2004)
    assert len(country)==14 and set(median.index)==set(MFG_NAMES)
    navy,green,grey = '#002855','#007c61','#52616b'
    with plt.rc_context({'font.family':'serif','font.serif':['Palatino','DejaVu Serif'],
                         'font.size':10,'pdf.fonttype':42}):
        fig,(left,right) = plt.subplots(1,2,figsize=(10.6,5.8),gridspec_kw={'width_ratios':[1,1.06]})
        fig.subplots_adjust(left=.064,right=.977,top=.83,bottom=.23,wspace=.84)
        def dots(ax,first,second,rows,legend1,legend2):
            y=np.arange(len(rows))
            ax.grid(axis='x',color='#dce1e4',lw=.65)
            ax.set_axisbelow(True)
            ax.axvline(0,color='#82909a',lw=1)
            ax.hlines(y,np.minimum(first,second),np.maximum(first,second),color='#9aa8b1')
            ax.scatter(first,y,s=29,color=navy,zorder=4,label=legend1)
            ax.scatter(second,y,s=32,marker='D',facecolor='white',edgecolor=green,
                       linewidths=1.3,zorder=5,label=legend2)
            ax.set_yticks(y,rows)
            ax.set_ylim(-.6,len(rows)-.4)
            ax.xaxis.set_major_locator(MultipleLocator(1))
            ax.tick_params(length=0,pad=4)
            ax.spines[:].set_visible(False)
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,
                      handletextpad=.13,columnspacing=1.1,fontsize=9)
            ax.set_xlabel('Percentage points per year',fontsize=9,color=grey)
        dots(left,country.actual,country.predicted,country.country,'Observed','Implied by peers')
        for tick in left.get_yticklabels():
            if tick.get_text()=='CAN': tick.set_weight('bold')
        dots(right,median[2000],median[2004],median.index.map(MFG_NAMES),'2000 break','2004 break')
        for ax,title,subtitle in [(left,'How large was each slowdown?','Market TFP, 14 economies, 2004 break'),
                                  (right,'Which branches slowed?','Median TFP slowdown, 11 manufacturing economies')]:
            ax.set_title(title,loc='left',y=1.115,pad=0,fontsize=15,color=navy,weight='bold')
            ax.text(0,1.050,subtitle,transform=ax.transAxes,fontsize=9,color=grey)
        fig.text(.025,.066,'Growth before the break minus growth after it, 1995–2019. Each country receives equal weight. Foreign industry changes use the other 13 countries.',fontsize=8,color=grey)
        fig.text(.025,.035,'¹ The European group includes machinery repair. Sources include national growth accounts and EU KLEMS & INTANProd.',fontsize=8,color=grey)
        for ext in ['pdf','png']:
            fig.savefig(ROOT/'figures'/('international_industry_detail.'+ext),dpi=160,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    main()
