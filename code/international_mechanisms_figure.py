"""Plot the financial-crisis timing test and the KLEMS labour-productivity accounts."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/additional_growth_accounts/results/industry_mechanisms'


def main():
    models = pd.read_csv(DATA/'models.csv')
    crisis = models.query('effects=="country+industry" and regressors=="crisis_output_hit" and sensitivity=="baseline"')
    parts = pd.read_csv(DATA/'growth_accounting.csv').query('period=="late"')
    navy, green, grey = '#002855', '#007c61', '#53636c'
    panels=[('market11','broad','Broad industries',navy,'o'),('manufacturing10','manufacturing','Manufacturing branches',green,'D')]
    with plt.rc_context({'font.family':'serif','font.serif':['Palatino','DejaVu Serif'],
                         'font.size':10,'pdf.fonttype':42}):
        fig,(left,right)=plt.subplots(1,2,figsize=(10.6,4.7),gridspec_kw={'width_ratios':[1,1]})
        fig.subplots_adjust(left=.085,right=.98,top=.80,bottom=.28,wspace=.57)
        for j,(sample,label,legend,color,marker) in enumerate(panels):
            bounds=crisis[crisis['sample']==sample].set_index('outcome').loc[['drop_crisis','drop_rebound','drop_late']]
            x=np.arange(3)+(j-.5)*.14
            left.errorbar(x,bounds.beta,yerr=[bounds.beta-bounds.low,bounds.high-bounds.beta],
                          color=color,marker=marker,markerfacecolor=color if j==0 else 'white',
                          linestyle='none',capsize=3,markersize=6,lw=1.4,label=legend)
            ids=['tfp','other_capital','ict','intangibles','labor_composition']
            p=parts[parts.panel==label].set_index('component')
            vals=p.loc[['drop_'+k+'_late' for k in ids]].mean_component
            y=np.arange(5)+(j-.5)*.33
            right.barh(y,vals,height=.29,color=color)
        left.set_title('Does the crisis hit persist?',loc='left',y=1.12,color=navy,size=15)
        right.set_title('What slowed output per hour?',loc='left',y=1.12,color=navy,size=15)
        left.text(0,1.045,'TFP slowdown per point of output growth lost in 2008–09',transform=left.transAxes,color=grey,fontsize=9)
        right.text(0,1.045,'Mean contribution, 1996–2004 versus 2012–19',transform=right.transAxes,color=grey,fontsize=9)
        left.set_xticks(range(3),['2008–09','2010–11','2012–19'])
        left.set_xlim(-.45,2.45)
        left.set_ylabel('Percentage points')
        left.axhline(0,color=grey,lw=.9)
        left.yaxis.set_major_locator(MultipleLocator(.25))
        right.set_yticks(range(5),['Measured TFP','Other tangible capital','ICT equipment','Intangibles','Labour composition'])
        right.invert_yaxis()
        right.set_xlabel('Percentage points per year')
        right.xaxis.set_major_locator(MultipleLocator(.4))
        for ax,axis in [(left,'y'),(right,'x')]:
            ax.grid(axis=axis,lw=.6,color='#dce1e4')
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
        fig.legend(*left.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.50,.10),
                   ncol=2,frameon=False)
        fig.text(.035,.076,'Left: 14 broad-industry and 11 manufacturing economies. Whiskers show 95% country-clustered intervals, conditional on country and industry effects.',fontsize=8,color=grey)
        fig.text(.035,.035,'Right: equal-weight means of 153 broad and 103 manufacturing country–industry observations. Sources: national growth accounts and EU KLEMS & INTANProd.',fontsize=8,color=grey)
        for ext in ['pdf','png']:
            fig.savefig(ROOT/'figures'/('international_mechanisms.'+ext),dpi=160,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    main()
