"""Post-evaluation identifiability, paired sign geometry and independent measurement checks."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from direction import center,loss,dump,report
from run_readout import panels,OLD
def feasible(b,r,winners,competitors):
    limits=[-np.inf,np.inf]
    for k,(a,js) in enumerate(zip(winners,competitors)):
        for j in js:
            if j==a:continue
            c=b[k,a]-b[k,j];v=r[k,a]-r[k,j]
            if abs(v)<1e-13:
                if c<1e-10:return [False,False]
            elif v>0:limits[0]=max(limits[0],(1e-10-c)/v)
            else:limits[1]=min(limits[1],(1e-10-c)/v)
    l,h=limits
    return [bool(max(l,0)<h),bool(l<min(0,h))]
def classcheck(d):
    rng=np.random.default_rng(912);valid=[];origin=[]
    for g in sorted(set(d.ids)):
        tr=np.flatnonzero(d.ids!=g);te=np.flatnonzero((d.ids==g)&np.isin(d.stage,d.stage[tr]))
        cols=np.argsort(-np.var(d.mid[tr],axis=0),kind='stable')[:256]
        x=d.mid[tr][:,cols];q=d.mid[te][:,cols];labs=d.stage[tr];order=sorted(set(labs))
        ds=((q[:,None]-x[None,:])**2).mean(-1)
        def evaluate(lab):
            group=np.stack([ds[:,lab==t].mean(1) for t in order],axis=1)
            return list(np.array(order)[group.argmin(1)]==d.stage[te])
        p=np.mean([np.mean(evaluate(rng.permutation(labs))) for _ in range(200)])
        valid.append((len(te),sum(evaluate(labs)),float(p)))
    for s in sorted(set(d.stage)):
        tr=np.flatnonzero(d.stage!=s);te=np.flatnonzero((d.stage==s)&np.isin(d.ids,d.ids[tr]))
        if not len(te):continue
        cols=np.argsort(-np.var(d.mid[tr],axis=0),kind='stable')[:256]
        xx=d.mid[:,cols];zz=xx.copy()
        # Test stage mean is computed without outcomes, only for the descriptive identity probe.
        for t in set(d.stage):zz[d.stage==t]-=xx[d.stage==t].mean(0)
        labels=d.ids[tr];cats=sorted(set(labels));p=[]
        for key in cats:p.append(((zz[te]-zz[tr[labels==key]].mean(0))**2).mean(-1))
        origin.extend(zip((np.array(cats)[np.argmin(p,axis=0)]==d.ids[te]).tolist(),[1/len(cats)]*len(te)))
    return dict(held_line_stage=dict(n=sum(n for n,_,_ in valid),correct=int(sum(v for _,v,_ in valid)),shuffled=float(sum(n*p for n,_,p in valid)/sum(n for n,_,_ in valid))),
                held_stage_line=dict(n=len(origin),correct=int(sum(a for a,b in origin)),balanced_chance=float(np.mean([b for a,b in origin]))))
def align(d):
    """Within-stage distance alignment; permutation is stage restricted and descriptive."""
    rng=np.random.default_rng(443);values=[]
    for t in sorted(set(d.stage)):
        ix=np.flatnonzero(d.stage==t)
        if len(ix)<4:continue
        x=d.mid[ix];cols=np.argsort(-x.var(0),kind='stable')[:256];x=x[:,cols]
        y=center(d.y[ix]);p,q=np.triu_indices(len(ix),1)
        dx=np.sqrt(np.mean((x[:,None]-x[None,:])**2,-1))[p,q]
        dy=np.sqrt(np.mean((y[:,None]-y[None,:])**2,-1))
        def corr(v):return float(np.corrcoef(dx,v)[0,1])
        actual=corr(dy[p,q]);perm=[]
        for _ in range(500):
            s=rng.permutation(len(ix));perm.append(corr(dy[s[p],s[q]]))
        values.append(dict(stage=str(t),n=len(ix),corr=actual,null95=np.quantile(perm,[.025,.975]).tolist()))
    return values
def run():
    d,rep,_=panels('CHLA9');z=np.load('out/CHLA9.npz');res=json.load(open('CHLA9_results.json'));geo=[];rows=list(zip(d.ids[z['i']],d.stage[z['i']]))
    for case in res['cases']:
        a,b=case['a'],case['b'];pair=[case['i'],case['j']]
        ix=[np.flatnonzero((z['fold']==case['fold'])&(z['i']==i))[0] for i in pair]
        baseline=z['common'][ix];links=[]
        for own,swap in [('old','old_swap'),('own','swapped')]:
            m=case['result'][own]['did'];s=case['result'][swap]['did']
            r=z[own][ix]-baseline;p=z[own][ix]
            ma=feasible(baseline,r,[a,b],[[b],[a]])
            full=feasible(baseline,r,[a,b],[range(p.shape[1])]*2)
            links.append(dict(name=own,even=(m+s)/2,odd=(m-s)/2,pair_positive=ma[0],pair_negative=ma[1],full_positive=full[0],full_negative=full[1]))
        geo.append(dict(stage=case['stage'],ids=case['ids'],genes_same_start=bool(np.array_equal(d.start[pair[0]],d.start[pair[1]])),methods=links))
    counts={}
    for idx,key in enumerate(['old','own']):
        by=[v['methods'][idx] for v in geo];counts[key]={n:sum(v[n] for v in by) for n in ['pair_positive','pair_negative','full_positive','full_negative']}
        counts[key].update(odd_wrong=sum(v['odd']< -1e-10 for v in by),odd_right=sum(v['odd']>1e-10 for v in by),
                           max_abs_even_first=float(max(abs(x['methods'][idx]['even']) for x in geo if x['stage']=='vdc1')))
    sign_detail={v['stage']:{} for v in geo}
    for stage in sign_detail:
        subset=[c for c in res['cases'] if c['stage']==stage]
        sign_detail[stage]={n:[sum(c['result'][n]['did']>1e-10 for c in subset),sum(c['result'][n]['strict'] for c in subset)] for n in ['own','swapped','old','old_swap']}
    diff={g:float(res['by_origin']['own'][g]-v) for g,v in res['by_origin']['swapped'].items()}
    technical=json.load(open(OLD/'audit.json'))['challenge']['CHLA9_low']['rotations']
    pd,rr,_=panels('PDO');err=json.load(open('pdo_extract.json'))['axes'];unc=[a['leave_tick_error'] for a in err]
    safe={}
    for i,(g,c) in enumerate(zip(pd.ids,pd.stage)):
        a=int(pd.y[i].argmax());marg=min(min(rr[i][a])-max(rr[i][k]) for k in range(len(unc)) if k!=a)
        robust=min(min(rr[i][a])-max(rr[i][k])-unc[a]-unc[k] for k in range(len(unc)) if k!=a)
        safe[g+'_'+c]=dict(best=pd.acts[a],gap=float(marg),with_axis_allowance=float(robust))
    exact={}
    for stage in sorted(set(pd.stage)):
        ix=np.flatnonzero(pd.stage==stage);pairs=[]
        for ni,i in enumerate(ix):
            for j in ix[ni+1:]:
                a=safe[pd.ids[i]+'_'+stage];b=safe[pd.ids[j]+'_'+stage]
                if min(a['with_axis_allowance'],b['with_axis_allowance'])>0 and a['best']!=b['best']:pairs.append([pd.ids[i],pd.ids[j]])
        exact[stage]=pairs
    dump('diagnostic.json',dict(geometry=geo,counts=counts,by_stage=sign_detail,source_diff=diff,replication=technical,
         identifiable_sign_support=all(min(c['training_signs'])>0 for c in res['cases']),stage_RNA=classcheck(d),RNA_function_distances=align(d),
         pdo_per_menu=safe,pdo_axis_robust_pairs=exact))
if __name__=='__main__':run()

