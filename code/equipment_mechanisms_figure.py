"""Plot the historical order-book test and the accounting for relative producer prices."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equipment_mechanisms_data import OUT

ROOT=Path(__file__).resolve().parents[1]


def plot(out):
    orders=pd.read_csv(out/'precrisis_cycle_predictions.csv').query(
        'training_end==2007 and case=="all" and exposure=="orders_change"').set_index('outcome')
    orders=orders.loc[['crisis','rebound','first','later']]
    account=pd.read_csv(out/'group_comparisons.csv').query(
        'test=="accounts" and case=="all" and period=="quieter_windows"').set_index('variable').change
    labels=['Gross-output TFP','Intermediate prices','Capital rental prices','Labour input prices','Revenue/cost ratio']
    vals=[-account.go_tfp,account.intermediates_price_contribution,account.capital_price_contribution,
          account.labor_price_contribution,account.wedge_growth]
    np.testing.assert_allclose(sum(vals)+account.chain_remainder,account.price,atol=1e-8)
    blue,green,grey='#002855','#007c61','#435660'
    with plt.rc_context({'font.family':'serif','font.serif':['Palatino','DejaVu Serif'],'font.size':10,'pdf.fonttype':42}):
        fig,(left,right)=plt.subplots(1,2,figsize=(10.8,4.9))
        fig.subplots_adjust(left=.075,right=.965,top=.79,bottom=.26,wspace=.76)
        for ax,title,subtitle in [(left,'What did orders predict?','Change in the equipment TFP growth lead (pp/year)'),
                                  (right,'Why did relative prices rise?','Contributions to the change in inflation (pp/year)')]:
            ax.set_title(title,loc='left',y=1.15,fontsize=15,color=blue)
            ax.text(0,1.055,subtitle,transform=ax.transAxes,color=grey,fontsize=10)
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(length=3)
        x=np.arange(4)
        left.axhline(0,color='#999999',lw=.8)
        left.bar(x-.16,orders.actual,.30,color=blue,label='Observed')
        left.bar(x+.16,orders.predicted,.30,color=green,label='Predicted from orders')
        left.set_xticks(x,['2008–09','2010–11','2012–15','2016–19'])
        left.set_ylim(-4.4,1.5)
        left.legend(loc='lower center',bbox_to_anchor=(.48,-.30),ncol=2,frameon=False,fontsize=9,handlelength=1)
        right.axvline(0,color='#999999',lw=.8)
        for j,v in enumerate(vals):
            right.barh(j,v,.55,color=blue if v>=0 else green)
            right.text(v+(.03 if v>=0 else -.03),j,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=9)
        right.invert_yaxis()
        right.set_yticks(range(len(labels)),labels)
        right.set_xlim(-.46,1.12)
        fig.text(.075,.073,'Left: six European economies, 42 matched branches by country. Slopes estimated over 1997–2007. Changes relative to 1997–2004.',fontsize=8.2,color=grey)
        fig.text(.075,.037,'Right: eight economies, ten branches, 1997–2004 versus 2012–19. The small chain-index remainder rounds to zero. Sources: industry accounts and DG ECFIN.',fontsize=8.2,color=grey)
        for ext in ['pdf','png']:
            fig.savefig(ROOT/'figures'/f'equipment_mechanism_tests.{ext}',dpi=200,transparent=(ext=='pdf'))
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    plot(p.parse_args().output)
