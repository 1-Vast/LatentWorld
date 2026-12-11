"""Finite predictive query state experiments on RNA and functional time courses."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import copy, json, sys, hashlib, importlib.util
import numpy as np

ROOT=Path('/root/autodl-tmp'); OUT=Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'lcw_route1_state12_20261210/action'
def loadmod(path,title):
    spec=importlib.util.spec_from_file_location(title,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def rngaxes(seed,n,ids):
    return np.sort(np.random.default_rng(seed).choice(ids,n,replace=False))
def centered(a):return a-a.mean(-1,keepdims=True)
def step_score(pred,truth,groups):
    e=np.sqrt(np.mean((pred-truth)**2,-1))
    return float(np.mean([e[groups==g].mean() for g in np.unique(groups)]))
def norm(m):return m/max(np.linalg.norm(m),1e-10)
def ridge(x,y,reg):
    return np.linalg.solve(x.T@x+reg*len(x)*np.eye(x.shape[-1]),x.T@y)
def loss(values):
    return float(np.mean(values)) if values else None

def prep_rna():
    data=ROOT/'lcw_stage1b_routes_20261210/large/temporal/edges.npz'
    f=np.load(data);tr=f['split']=='train'
    shared=np.flatnonzero((f['source_observed'][tr]&f['target_observed'][tr]).all(0))
    panel=rngaxes(406,32,shared); qa=rngaxes(1701,32,np.setdiff1d(shared,panel));qb=rngaxes(1722,32,np.setdiff1d(shared,np.r_[panel,qa]));allq=np.r_[qa,qb]
    def bags(g):
        q={};m={}
        for s in ['source','target']:
            x=g[s+'_x'];valid=g[s+'_valid']
            q[s]=np.stack([np.quantile(b[ok][:,panel],[.1,.3,.5,.7,.9],axis=0).T.ravel() for b,ok in zip(x,valid)])
            m[s]=np.stack([b[ok][:,allq].mean(0) for b,ok in zip(x,valid)])
        return q,m
    def trajectories(g,label):
        q,m=bags(g); group=g['group_id']; tags=g['trajectory_id'];stage=g['step_index']
        trajectories=[]
        for study in sorted(set(g['background_id'])):
            mask=g['background_id']==study
            l=int(stage[mask].max())+1;xs=[];ys=[];ids=[];splits=[]
            for idt in sorted(set(tags[mask])):
                idx=np.flatnonzero(mask&(tags==idt));idx=idx[np.argsort(stage[idx])]
                assert len(set(group[idx]))==len(set(g['split'][idx]))==1 and (stage[idx]==np.arange(len(idx))).all()
                assert (g['target_id'][idx[:-1]]==g['source_id'][idx[1:]]).all()
                # Retain incomplete trajectories by window. Training checks use observed-interval masks.
                x=np.full((l+1,q['source'].shape[-1]),np.nan);y=np.full((l,64),np.nan)
                x[:len(idx)]=q['source'][idx];x[len(idx)]=q['target'][idx[-1]];y[:len(idx)]=m['target'][idx]
                xs.append(x);ys.append(y);ids.append(group[idx[0]]);splits.append(g['split'][idx[0]])
            trajectories.append((label or study,np.stack(xs),np.stack(ys),np.array(ids),np.array(splits)))
        return trajectories
    inputs=trajectories(f,None)
    ef=np.load(ROOT/'lcw_stage1b_twenty_20261210/external/hues8_edges.npz')
    em=ef['source_observed'].all(0)&ef['target_observed'].all(0)
    return inputs,trajectories(ef,'HUES8')[0],panel,allq,em
def gene_trials():
    return [('basis',v) for v in ['functional','lag','mix','difference','whiten']]+[('shape',v) for v in ['rank1','rank4','rank8','hybrid','complement']]+[('decay',v) for v in ['zero','identity','half','diag','residual']]+[('obs',v) for v in ['linear','partial','stage','pair','shrink']]+[('supervise',v) for v in ['ref','history','joint','two','late']]+[('scale',v) for v in ['weak','strong','isotropic','unit','correlation']]
def drug_trials():
    return [('basis',v) for v in ['functional','lag','mix','difference','whiten']]+[('obs',v) for v in ['partial','stage','pair','shrink','nearest']]+[('shape',v) for v in ['rank1','rank4','rank8','hybrid','complement']]+[('supervise',v) for v in ['ref','history','joint','two','late']]+[('decay',v) for v in ['zero','identity','half','diag','residual']]+[('scale',v) for v in ['weak','strong','isotropic','unit','correlation']]
BASE=dict(basis='pca',shape='rank2',decay='free',obs='linear_base',supervise='current',scale='default')
def flat(x,y,idx):
    a,b=x[idx].reshape(-1,x.shape[-1]),y[idx].reshape(-1,y.shape[-1])
    ok=np.isfinite(a).all(1)&np.isfinite(b).all(1)
    return a[ok],b[ok]
def partition(x,y,tr,ids,drug):
    # Each culture has equal influence on the stage reference; group size may vary in RNA.
    def mean(a,j):
        rows=tr[np.isfinite(a[tr,j,0])]
        return np.mean([a[rows[ids[rows]==g],j].mean(0) for g in np.unique(ids[rows])],0)
    xm=np.stack([mean(x,j) for j in range(x.shape[1])]);ym=np.stack([mean(y,j) for j in range(y.shape[1])])
    a=x-xm;b=y-ym
    if drug:
        sel=np.argsort(np.nanmean(a[tr]**2,(0,1)),kind='stable')[-64:]
        a=a[:,:,sel]
    else:sel=np.arange(a.shape[-1])
    std=np.maximum(.15,np.sqrt(np.nanmean(a[tr]**2,(0,1))))
    return a/std,b,dict(xm=xm[:,sel],ym=ym,std=std,sel=sel)
def transform(x,y,tr,ids,act,cfg,drug,prep=None):
    a,b,stats=prep if prep is not None else partition(x,y,tr,ids,drug)
    T,Y=flat(a[:,1:],b[:,:,act],tr)
    if drug:Y=centered(Y)
    R,Q=flat(a[:,:-1],b[:,:,act],tr)
    if drug:Q=centered(Q)
    Z=norm(T.T); signature=norm(T.T@Y);lag=norm(R.T@Q)
    arr={
        'pca':Z,'functional':signature,'lag':lag,
        'mix':np.c_[signature,lag],'difference':norm(flat(a[:,1:]-a[:,:-1],b[:,:,act],tr)[0].T@Y),
        'whiten':norm(ridge(T,Y,.35))
    }[cfg['basis']]
    if cfg['supervise']=='ref':arr=np.c_[norm(arr),.4*Z]
    if cfg['supervise']=='history':arr=np.c_[norm(arr),.75*lag]
    if cfg['supervise']=='joint':arr=np.c_[norm(arr),signature,lag]
    if cfg['supervise']=='two':
        r,q=flat(a[:,:-2],b[:,1:,act],tr);q=centered(q) if drug else q
        arr=np.c_[norm(arr),norm(r.T@q)]
    if cfg['supervise']=='late':
        late=np.isfinite(a[tr,-1,0]);r=a[tr[late],-1];q=b[tr[late],-1][:,act]
        q=centered(q) if drug else q
        arr=np.c_[norm(arr),norm(r.T@q)]
    if cfg['scale']=='correlation':
        arr=arr/np.maximum(np.linalg.norm(arr,axis=0),.001)
    rank={'rank1':1,'rank2':2,'rank4':4,'rank8':8,'hybrid':4,'complement':4}[cfg['shape']]
    U,s,_=np.linalg.svd(arr,full_matrices=False);rank=min(rank,int((s>max(1e-12,1e-8*s[0])).sum()))
    if cfg['shape'] in ('hybrid','complement'):
        r=min(2,rank);U=U[:,:r]
        alt=Z if cfg['shape']=='hybrid' else signature
        left=alt-U@(U.T@alt);v,s2,_=np.linalg.svd(left,full_matrices=False);nalt=min(2,int((s2>1e-9).sum()))
        U=np.c_[U,v[:,:nalt]]
    else:U=U[:,:rank]
    state=a@U
    sd=np.maximum(.05,np.nanstd(state[tr],axis=(0,1))); sd=np.ones_like(sd) if cfg['scale']=='unit' else sd
    return state/sd, b, {**stats,'U':U,'sd':sd}
def fit(x,y,tr,te,ids,act,cfg,drug,ar='open',prep=None,audit=True):
    z,b,w=transform(x,y,tr,ids,act,cfg,drug,prep)
    r=z.shape[-1];p={'weak':.1,'strong':4.,'isotropic':1.5}.get(cfg['scale'],.6)
    src,dst=flat(z[:,:-1],z[:,1:],tr); G=ridge(src,dst,p)
    if cfg['decay']=='zero':G*=0
    if cfg['decay']=='identity':G=np.eye(r)
    if cfg['decay']=='half':G=.5*(G+np.eye(r))
    if cfg['decay']=='diag':G=np.diag(np.diag(G))
    if cfg['decay']=='residual':G=np.eye(r)+ridge(src,dst-src,p)
    mid,Y=flat(z[:,1:],b,tr)
    if drug:Y=centered(Y)
    W=ridge(mid,Y,p)
    if cfg['obs']=='partial':
        # Ridge in the orthogonal RNA complement is available only through a learned lift from z.
        aa,_,_=prep if prep is not None else partition(x,y,tr,ids,drug)
        src2,_=flat(aa[:,1:],b,tr);comp=src2-(src2@w['U'])@w['U'].T
        W=W+ridge(mid,comp,p)@ridge(comp,Y-mid@W,p)
    if cfg['obs']=='shrink':W*=.5
    if cfg['obs']=='pair':
        # Nonuniform emphasis on queries whose training-origin variation is large.
        variance=np.std(Y,0);W*=np.clip(variance/np.maximum(np.median(variance),1e-6),.5,2.)
    if cfg['obs']=='linear':W=ridge(mid,Y,p/2)
    Wst=[]
    for s in range(y.shape[1]):
        ok=tr[np.isfinite(b[tr,s,0])]
        Yst=b[ok,s];Yst=centered(Yst) if drug else Yst
        Wst.append(.5*W+.5*ridge(z[ok,s+1],Yst,p) if cfg['obs']=='stage' else W)
    Wst=np.stack(Wst)
    def h(q,s):
        o=q@Wst[s]
        if cfg['obs']=='nearest':
            v=np.sum((q[:,None,:]-mid[None,:,:])**2,-1)/max(1,r)
            weights=np.exp(-(v-v.min(1,keepdims=True)));o=.5*o+.5*(weights@Y)/(weights.sum(1,keepdims=True))
        return o+w['ym'][s]
    outputs={}; weights=dict(**w,G=G,W=Wst,train=tr,valid=te)
    states={};init=z[te,0];prop=init
    for s in range(y.shape[1]):
        prop=prop@G
        if ar=='direct':
            ok=tr[np.isfinite(b[tr,s,0])];ys=b[ok,s]
            if drug:ys=centered(ys)
            # Identical input clock stage, depth and hidden rank; direct avoids repeated transition.
            zs=z[ok,0]; D=ridge(zs,ys,p)
            if cfg['decay']=='half':D*=.5
            elif cfg['decay']=='zero':D*=0
            elif cfg['decay']=='residual':D=.5*(D+Wst[s])
            elif cfg['decay']=='identity':D=Wst[s]
            elif cfg['decay']=='diag':D=ridge(zs,ys,p*2)
            if cfg['obs']=='stage':D=.5*(D+Wst[s])
            if cfg['obs']=='linear':D=ridge(zs,ys,p/2)
            if cfg['obs']=='shrink':D*=.5
            if cfg['obs']=='pair':D*=np.clip(np.std(ys,0)/max(1.e-6,np.median(np.std(ys,0))),.5,2.)
            if cfg['obs']=='nearest':
                dd=np.mean((init[:,None]-zs[None])**2,-1);e=np.exp(-(dd-dd.min(1,keepdims=True)));direct=.5*(init@D)+.5*(e@ys)/e.sum(1,keepdims=True)
            else: direct=init@D
            variants={'open':direct+w['ym'][s],'measured':h(z[te,s+1],s)}
            weights['D'+str(s)]=D
        else:
            variants={'open':h(prop,s),'measured':h(z[te,s+1],s),'skip':h(init,s),
                      'common':np.tile(w['ym'][s],(len(te),1)),'restart':h(z[te,s]@G,s)}
            states['open'+str(s)]=prop;states['measured'+str(s)]=z[te,s+1]
            if len(te)==2 and drug:
                variants['swap']=h(init+(prop-init)[::-1],s)
                variants['swap_measured']=h(init+(z[te,s+1]-init)[::-1],s)
            elif audit and len(set(ids[te]))>1 and not drug:
                # Deterministic all-donor group-balanced expected predicted output (linear heads); compute per-donor errors separately in audit if desired.
                sw=[]
                for k in range(len(te)):
                    ii=np.flatnonzero(ids[te]!=ids[te[k]])
                    sw.append(np.mean([np.mean(h(init[k]+(prop-init)[ll],s),0) for g in np.unique(ids[te[ii]]) for ll in [ii[ids[te[ii]]==g]]],0))
                variants['swap']=np.stack(sw)
        for k,v in variants.items():outputs.setdefault(k,[]).append(v)
    return {k:np.stack(v,1) for k,v in outputs.items()},weights,states

def main():
    go_rna();go_action()



def rscore(p,y,groups,selection,horizons):
    scores={}
    for s in horizons:
        ok=np.isfinite(y[:,s,0]); vals=p[ok,s][:,selection]; truth=y[ok,s][:,selection]
        if ok.any():scores[str(s+1)]=step_score(vals,truth,groups[ok])
    return scores

def rtrain(x,y,groups,sp,act,ext=None):
    tr=np.flatnonzero(sp=='train');val=np.flatnonzero(sp=='val');te=np.flatnonzero(sp=='test')
    assert not(set(groups[tr])&set(groups[val])) and not(set(groups[tr])&set(groups[te]))
    prep=partition(x,y,tr,groups,False)
    yd=y[:,:,act];localact=np.arange(len(act));devprep=partition(x,yd,tr,groups,False)
    rounds=gene_trials()
    logs=[];summ={};saved={};wout={}
    for model in ('open','direct'):
        def dev(c):
            p,_,_=fit(x,yd,tr,val,groups,localact,c,False,model,devprep,audit=False)
            scores=rscore(p['open'],yd[val],groups[val],localact,range(2))
            return np.mean(list(scores.values()))
        current=BASE.copy();parent=dev(current);trace=[]
        for k,(field,v) in enumerate(rounds,1):
            cand={**current,field:v};score=dev(cand)
            accept=score<parent-1e-7
            trace.append(dict(round=k,parent=float(parent),challenger=float(score),accepted=bool(accept),change=field+'='+str(v)))
            if accept:current,parent=cand,score
        logs.append(trace)
        for tag,c in [(model,current)]+([('matched_pca',{**current,'basis':'pca','supervise':'current','shape':{'hybrid':'rank4','complement':'rank4'}.get(current['shape'],current['shape'])})] if model=='open' else []):
            p,w,s=fit(x,y,tr,te,groups,act,c,False,model,prep)
            def score_all(method,p,y,grp):
                return {q:rscore(p,y,grp,sel,range(y.shape[1])) for q,sel in [('development_queries',act),('held_queries',np.arange(32,64))]}
            summ[tag]=dict(config=c,weights_rank=int(w['U'].shape[1]),scores={k:score_all(k,v,y[te],groups[te]) for k,v in p.items()})
            saved.update({tag+'_'+k:v for k,v in p.items()});saved.update({tag+'_state_'+k:v for k,v in s.items()});wout.update({tag+'_'+k:v for k,v in w.items()})
            if ext is not None:
                _,xe,ye,ge,se=ext
                xx=np.concatenate([x,xe]);yy=np.concatenate([y,ye]);gg=np.r_[groups,ge]
                p2,_,_=fit(xx,yy,tr,len(x)+np.arange(len(xe)),gg,act,c,False,model)
                # Only score actually measured external genes, honor both panel and query masks.
                if EXT_READY:
                    summ[tag]['external']={k:{q:rscore(v,ye,ge,sel,range(ye.shape[1])) for q,sel in [('development_queries',np.flatnonzero(EXT_MASK[:32])),('held_queries',np.flatnonzero(EXT_MASK[32:])+32)]} for k,v in p2.items()}
                    saved.update({tag+'_external_'+k:v for k,v in p2.items()});saved['external_y']=ye;saved['external_group']=ge
    saved.update(test_y=y[te],test_rows=te,test_groups=groups[te])
    return logs,summ,saved,wout
def dump(name,v):
    (OUT/name).write_text(json.dumps(v,indent=1,allow_nan=False))
def go_rna():
    global EXT_READY,EXT_MASK
    datasets,ext,panel,allq,mask=prep_rna();EXT_READY=bool(mask[panel].all());EXT_MASK=mask[allq]
    report={};traces={}
    for study,x,y,g,s in datasets:
        print('Starting',study,flush=True)
        l,r,p,w=rtrain(x,y,g,s,np.arange(32),ext if study=='Cuomo' else None)
        report[study]=r;traces[study]=l
        np.savez_compressed(OUT/(study+'_predictions.npz'),**p);np.savez_compressed(OUT/(study+'_weights.npz'),**w,genes=panel,query=allq)
    dump('rna_summary.json',report);dump('rna_trace.json',traces)
    ledger=[]
    for n,(k,v) in enumerate(gene_trials(),1):
        de={s:{a:t[i][n-1] for i,a in enumerate(['open','direct'])} for s,t in traces.items()}
        ledger.append(dict(round=n,change=k+'='+v,development=de,decision={s:('accept' if q['open']['accepted'] else 'retain_parent') for s,q in de.items()}))
    dump('rna_ledger.json',ledger)

def dloss(op,meas,y,groups,act,common):
    def measure(p):
        t=y[:,:,act];v=p[:,:,act]
        e=v-t;u=np.triu_indices(len(act),1);a,b=u
        pair=[]
        for i,j in combinations(range(len(t)),2):
            de=e[i]-e[j];pair.append(np.sqrt(np.mean((de[:,a]-de[:,b])**2,-1)).mean())
        if not pair:raise ValueError('validation differential requires multiple origins')
        regret=(t.max(-1)-np.take_along_axis(t,v.argmax(-1)[...,None],-1)[...,0]).mean()
        return np.array([np.mean(pair),regret])
    sc=np.maximum(.01,measure(common))
    return float(((measure(op)+measure(meas))/(2*sc)).mean())
def dmetrics(p,truth,rep,rows,act):
    t=truth[rows][...,act];pr=p[...,act];e=pr-t;de=e[:,0]-e[:,1]
    ia,ib=np.triu_indices(len(act),1);d=de[...,ia]-de[...,ib]
    ch=pr.argmax(-1);reg=t.max(-1)-np.take_along_axis(t,ch[...,None],-1)[...,0]
    rr=rep[rows][:,:,:,act];top=rr.argmax(-2);stable=(top==top[...,0,None]).all(-1)&((rr==rr.max(-2,keepdims=True)).sum(-2)==1).all(-1)
    pairs=stable[:,0]&stable[:,1]&(top[:,0,:,0]!=top[:,1,:,0]);flip=both=0
    for f,s in zip(*np.where(pairs)):
        a,b=top[f,:,s,0]
        flip+=int(pr[f,0,s,a]>pr[f,0,s,b] and pr[f,1,s,b]>pr[f,1,s,a]);both+=int(ch[f,0,s]==a and ch[f,1,s]==b)
    pre=pr[:,0]-pr[:,1];true=t[:,0]-t[:,1]
    a=np.sign(pre[...,ia]-pre[...,ib]);b=np.sign(true[...,ia]-true[...,ib]);ok=b!=0
    return dict(between=float(np.sqrt(np.mean(d*d,-1)).mean()),regret=float(reg.mean()),pair=float(np.sqrt(np.mean((e[...,ia]-e[...,ib])**2,-1)).mean()),direction=float(((a==b)[ok].sum()+.5*(a[ok]==0).sum())/ok.sum()),strict=int(flip),strict_menu=int(both),n_opposite=int(pairs.sum()))
def go_action():
    base=loadmod(OLD/'run.py','oldpanels');sources=list(base.panels())
    report={};verbose={};all_choices={k:[] for k in ('open','direct')}
    for name,ids,tags,x,reps,info in sources:
        print('Starting',name,flush=True)
        y=reps.mean(-1);n,ss,na=y.shape;allact=np.arange(na)
        order=sorted(allact,key=lambda a:hashlib.sha256(info['actions'][a].encode()).digest())
        held=np.sort(order[:max(2,na//3)]);act=np.setdiff1d(allact,held)
        rows=np.array(list(combinations(range(n),2)))
        results={};traces=[];selections=[]
        for f,te in enumerate(rows):
            tr=np.setdiff1d(np.arange(n),te);foldtrace={};picked={}
            for ar in ['open','direct']:
                if name=='CHLA9':
                    yd=y[:,:,act];localact=np.arange(len(act));pp={g:partition(x,yd,tr[tr!=g],ids,True) for g in tr}
                    c0=np.stack([yd[tr[tr!=g]].mean(0) for g in tr])
                    def dev(cfg):
                        op=[];meas=[]
                        for g in tr:
                            p,_,_=fit(x,yd,tr[tr!=g],np.array([g]),ids,localact,cfg,True,ar,pp[g],audit=False)
                            op.append(p['open'][0]);meas.append(p['measured'][0])
                        return dloss(np.array(op),np.array(meas),yd[tr],ids[tr],localact,c0)
                    current=BASE.copy();parent=dev(current);log=[]
                    for k,(field,v) in enumerate(drug_trials(),31):
                        cand={**current,field:v};score=dev(cand);take=score<parent-1e-7
                        log.append(dict(round=k,parent=float(parent),challenger=float(score),accepted=bool(take)))
                        if take:current,parent=cand,score
                    foldtrace[ar]=log;all_choices[ar].append(json.dumps(current,sort_keys=True))
                else:
                    mode_counts=Counter(all_choices[ar]);winner=min(mode_counts,key=lambda v:(-mode_counts[v],v));current=json.loads(winner)
                picked[ar]=current
                for label,c in [(ar,current)]+([('matched_pca',{**current,'basis':'pca','supervise':'current','shape':{'hybrid':'rank4','complement':'rank4'}.get(current['shape'],current['shape'])})] if ar=='open' else []):
                    p,w,states=fit(x,y,tr,te,ids,act,c,True,ar)
                    np.savez_compressed(OUT/f'{name}_{f}_{label}_weights.npz',**w)
                    for k,v in p.items():results.setdefault(label+'/'+k,[]).append(v)
            selections.append(picked);traces.append(foldtrace)
        pred={k:np.stack(v) for k,v in results.items()};old=np.load(OLD/'results'/f'{name}_predictions.npz')
        for key in ['direct_start','direct_measured','common']:pred['prior/'+key]=old[key]
        assert np.array_equal(old['rows'],rows)
        summ={}
        for k,p in pred.items():
            summ[k]={}
            for q,sel in [('all',allact),('held',held)]:
                d=dmetrics(p,y,reps,rows,sel);ch=p[...,sel].argmax(-1)
                d['decisions']=int(ch.size);d['same_common']=int((ch==pred['prior/common'][...,sel].argmax(-1)).sum())
                for key in ('skip','swap'):
                    d['same_'+key]=int((ch==pred['open/'+key][...,sel].argmax(-1)).sum())
                summ[k][q]=d
        report[name]=dict(metrics=summ,selected=selections,held_query_names=[info['actions'][a] for a in held],origin=ids.tolist())
        verbose[name]=traces
        np.savez_compressed(OUT/(name+'_predictions.npz'),**pred,rows=rows,measured=y,rep=reps,held=held,origin=ids)
    ledger=[]
    for n,(k,v) in enumerate(drug_trials(),31):
        counts={};details={}
        for route in ['open','direct']:
            rows=[f[route][n-31] for f in verbose['CHLA9']];counts[route]=sum(z['accepted'] for z in rows)
            details[route]={'n_folds':len(rows),'parent':float(np.mean([r['parent'] for r in rows])),'challenger':float(np.mean([r['challenger'] for r in rows])),'folds_accept':counts[route]}
        ledger.append(dict(round=n,change=k+'='+v,development=details,decision={'CHLA9_accepted_folds':counts['open'],'A673':'frozen design transfer after CHLA9 development'}))
    dump('action_summary.json',report);dump('action_trace.json',verbose);dump('action_ledger.json',ledger)
if __name__=='__main__':
    if len(sys.argv)<3:main()
    elif sys.argv[2]=='rna':go_rna()
    else:go_action()

