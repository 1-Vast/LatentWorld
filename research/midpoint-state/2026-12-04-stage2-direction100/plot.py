"""Plot the first lexicographic confirmed pair from the stage with the most stable disagreements."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
j=json.load(open('audit.json'))['challenge']['CHLA9_low']['stable_pairs']
counts=Counter(v['stage'] for v in j);stage=min(counts,key=lambda s:(-counts[s],s))
row=sorted([v for v in j if v['stage']==stage],key=lambda v:v['ids'])[0]
m=json.load(open('measured.json'))['panels']['CHLA9_low']['metrics']
fig,(a,b)=plt.subplots(1,2,figsize=(10.3,3.9),gridspec_kw={'width_ratios':[1,1.15]},layout='constrained')
for i,(g,ys,color) in enumerate(zip(row['ids'],row['observed_gap_each'],['#28617a','#a14e38'])):
    y=np.array(ys)*[1,-1][i];a.scatter(i+np.array([-.10,0,.10]),y,color=color,s=40)
    a.hlines(y.mean(),i-.20,i+.20,color=color,lw=2)
a.axhline(0,color='#777',lw=.9,ls='--')
a.set_xticks([0,1],['Lineage '+g for g in row['ids']]);a.set_xlim(-.5,1.5)
a.set_title('A reproducible difference after '+stage.upper());a.set_ylabel('Measured utility: '+row['best'][0]+' minus '+row['best'][1])
order=['direct_full','swapped','common','own']
labels=['Direct ridge','Swapped displacement','Common response','Measured midpoint']
v=[m[k] for k in order];b.barh(range(4),v,color=['#849499','#bbb4ad','#66858b','#a14e38'])
b.set_yticks(range(4),labels);b.invert_yaxis();b.set_xlim(0,max(v)*1.28)
for i,u in enumerate(v):b.text(u+.001,i,f'{u:.5f}',va='center',fontsize=9)
b.set_title('All 48 choices, lower is better');b.set_xlabel('Mean full-menu regret')
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
fig.savefig('decision.png',dpi=165);plt.close(fig)

