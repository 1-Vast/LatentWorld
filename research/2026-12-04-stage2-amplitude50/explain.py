"""Attribute decision changes to baseline, state identity and attainable action lines."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from develop import dump
from evaluate import OUT
from audit import cost,envelope
def run():
    rows=json.load(open(OUT/'Ewing_pair_index.json'));act=json.load(open('results.json'))['acts'];rs=[]
    with np.load(OUT/'Ewing_pair.npz') as z:
        for v in rows:
            name=v['key']; k=name+'/';fold=name.split('/')[0];y=z[k+'y'];b=z[k+'b']
            other=next(u for u in rows if u['key'].split('/')[0]==fold and u['stage']==v['stage'] and u['origin']!=v['origin'])
            dp=z[k+'forecast/mse/direct'];wrong=z[other['key']+'/forecast/mse/direct']
            rs.append(dict(key=name,origin=v['origin'],stage=v['stage'],common=cost(y,b),direct=cost(y,dp),
                wrong_direct=cost(y,wrong),direct_wrong_same=bool(dp.argmax()==wrong.argmax()),
                truth=act[y.argmax()],prior=act[b.argmax()],chosen=act[dp.argmax()]))
        # Largest observed cost under the common choice, first stable index on ties. An illustrative post-hoc example.
        example=max(rs,key=lambda r:r['common']);k=example['key']+'/';b=z[k+'b'];y=z[k+'y'];chosen={}
        for m in ['mse','spo','direct_plus','direct']:
            full=z[k+'forecast/'+m+'/full'];r=full-b
            ix=envelope(b,r);chosen[m]=dict(actions=[act[u] for u in ix],best_attainable=float(y.max()-max(y[ix])))
        aggregate={}
        for stage in sorted({r['stage'] for r in rs}):
            rr=[r for r in rs if r['stage']==stage];aggregate[stage]={s:float(np.mean([r[s] for r in rr])) for s in ['common','direct','wrong_direct','direct_wrong_same']}
        dump('attribution.json',dict(by_stage=aggregate,all={s:float(np.mean([r[s] for r in rs])) for s in ['direct','wrong_direct','direct_wrong_same']},
              illustrative_case={**example,'reachable':chosen},distinct_real_menus=len({(v['origin'],v['stage']) for v in rs})))
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:return
        fig,ax=plt.subplots(figsize=(7.8,3.8))
        grid=np.linspace(0,1,101)
        incumbent=int(np.argmax(b));challenger=int(np.argmax(y))
        for mode,title,color in [('mse','Squared-error direction','#184f6e'),('spo','Full-menu SPO+ direction','#ad4e31')]:
            r=z[k+'forecast/'+mode+'/full']-b
            gap=b[challenger]-b[incumbent]+grid*(r[challenger]-r[incumbent])
            ax.plot(grid,gap,lw=2.4,color=color,label=title)
            if gap[0]*gap[-1]<0:
                threshold=-gap[0]/(gap[-1]-gap[0]);ax.scatter([threshold],[0],color=color,zorder=5)
                ax.annotate(f'Switch at {threshold:.3f}',(threshold,0),xytext=(7,8),textcoords='offset points')
        ax.axhline(0,color='#606060',ls='--',lw=1)
        ax.legend(frameon=False,loc='upper left');ax.grid(alpha=.15);ax.set_xlabel('Correction amplitude')
        ax.set_ylabel('Predicted advantage, '+act[challenger]+' minus '+act[incumbent])
        ax.set_title('A673, origin R'+example['origin']+', '+example['stage']+'   |   observed best: '+example['truth'])
        fig.tight_layout();fig.savefig('crossing.png',dpi=160);plt.close(fig)
if __name__=='__main__':run()

