"""Propagate observable population moments; model selection precedes test endpoint scoring."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

BASE = Path('/root/autodl-tmp/lcw_corpora_20261204')


def bag(x, valid, keep):
    cells = x[valid][:, keep].astype('float64')
    data = np.stack((cells, cells > 0), axis=-1)
    n = len(data)
    mean = data.mean(0)
    centered = data - mean
    cov = np.einsum('ngi,ngj->gij',centered,centered) / max(n*(n-1),1)
    # Covariance of the mean uses actual draws; the halves are a consistency diagnostic.
    half = (data[::2].mean(0)-data[1::2].mean(0))/2 if n>1 else np.zeros_like(mean)
    return mean,cov,half,n


def prepare():
    f=np.load(BASE/'large/temporal/edges.npz',allow_pickle=False)
    fields={k:f[k] for k in f.files if k not in ('source_x','target_x')}
    expr={side:f[side+'_x'] for side in ('source','target')}
    for study in ('Cuomo','Jerber'):
        rows=np.flatnonzero(fields['background_id']==study)
        keep=fields['source_observed'][rows[0]]
        assert np.all(fields['source_observed'][rows]==keep) and np.all(fields['target_observed'][rows]==keep)
        store={}
        metadata={}
        for r in rows:
            for side in ('source','target'):
                label=fields[side+'_id'][r]
                if label in store:
                    continue
                store[label]=bag(expr[side][r],fields[side+'_valid'][r],keep)
                day=(fields['source_time_hours'][r] + (fields['elapsed_hours'][r] if side=='target' else 0))
                metadata[label]=[str(fields['trajectory_id'][r]),int(day),str(fields['group_id'][r]),str(fields['source_canonical_donor_id'][r]),str(fields['split'][r])]
        ids=sorted(store)
        np.savez_compressed(study+'-bags.npz',key=np.array(ids),meta=np.array([metadata[i] for i in ids]),
                            mean=np.stack([store[i][0] for i in ids]),cov=np.stack([store[i][1] for i in ids]),
                            half=np.stack([store[i][2] for i in ids]),n=[store[i][3] for i in ids],
                            genes=fields['feature_names'][keep])
    print('prepared transport training input',flush=True)


def center(x):
    return x-x.mean(0)


def positive(mat,floor):
    vals,vec=np.linalg.eigh(mat)
    return (vec*np.maximum(vals,floor)[:,None,:]) @ vec.transpose(0,2,1)


class Step:
    def __init__(self, input_x, output_y, noise, config):
        width,pool,ridge,correct,groups,kernel = config
        self.width=width
        x,y=input_x[...,:width],output_y[...,:width]
        self.start,self.end=x.mean(0),y.mean(0)
        s=np.maximum(x.std(0),np.array([.015,.01])[:width])
        self.scale=s
        xx=(x-self.start)/s
        yy=y-self.end
        cov=np.einsum('ngi,ngj->gij',xx,xx)/len(x)
        measure=noise[:,:,:width,:width].mean(0)/s[:,:,None]/s[:,None,:]
        xy=np.einsum('ngi,ngj->gij',xx,yy)/len(x)
        ref=np.argsort(np.argsort(input_x[:,:,1].mean(0),kind='stable'),kind='stable')*groups//len(s)
        for g in np.unique(ref):
            use=ref==g
            for a in (cov,measure):
                a[use]=(1-pool)*a[use]+pool*a[use].mean(0)
            # Standardise target scale when sharing parameters across genes.
            sy=np.maximum(output_y.std(0),np.array([.015,.01]))[use,:width]
            corr=xy[use]/sy[:,None,:]
            xy[use]=((1-pool)*corr+pool*corr.mean(0))*sy[:,None,:]
        eye=np.eye(width)
        self.cov=cov
        true=positive(cov-correct*measure,.005)
        self.operator=np.linalg.solve(true+ridge*eye,xy)
        self.filter=np.linalg.solve(cov+.015*eye,true) if correct else np.broadcast_to(eye,true.shape)
        self.kernel=kernel
        if kernel:
            self.train=xx.reshape(len(x),-1)
            err=yy-np.einsum('ngi,gij->ngj',xx,self.operator)
            K=self._kernel(self.train)
            self.coef=np.linalg.solve(K+.7*np.eye(len(K)),err.reshape(len(x),-1))

    def _kernel(self,x):
        return np.exp(-cdist(x,self.train,'sqeuclidean')/(2*self.train.shape[1]))

    def predict(self,data,observe):
        x=(data[...,:self.width]-self.start)/self.scale
        if observe:
            x=np.einsum('ngi,gij->ngj',x,self.filter)
        yy=np.einsum('ngi,gij->ngj',x,self.operator)
        if self.kernel:
            yy += (self._kernel(x.reshape(len(x),-1))@self.coef).reshape(yy.shape)
        return yy+self.end


class Direct:
    def __init__(self,x,y,kind,lam):
        self.tr=x.mean(0)
        self.scale=np.maximum(x.std(0),[.015,.01])
        self.X=((x-self.tr)/self.scale).reshape(len(x),-1)
        self.y=y.mean(0)
        self.kind=kind
        self.n_features=self.X.shape[1]
        k=self.gram(self.X)
        self.k_mean=k.mean(0)
        self.k_mean_all=k.mean()
        k=k-k.mean(1)[:,None]-self.k_mean+self.k_mean_all
        self.alpha=np.linalg.solve(k+lam*np.eye(len(k)),center(y).reshape(len(y),-1))

    def gram(self,z):
        if self.kind=='linear':
            return z@self.X.T/self.n_features
        return np.exp(-cdist(z,self.X,'sqeuclidean')/(2*self.n_features))

    def predict(self,x):
        k=self.gram(((x-self.tr)/self.scale).reshape(len(x),-1))
        k=k-k.mean(1)[:,None]-self.k_mean+self.k_mean_all
        return (k@self.alpha).reshape(len(x),*self.y.shape)+self.y


def data(study):
    f=np.load(study+'-bags.npz')
    meta=f['meta']
    times=sorted(set(meta[:,1].astype(int)))
    lookup={(r[0],int(r[1])):i for i,r in enumerate(meta)}
    def schedules(phase,role):
        ts=[times[j] for j in phase]
        units=[h for h in sorted(set(meta[meta[:,-1]==role,0])) if all((h,t) in lookup for t in ts)]
        return np.array([[lookup[h,t] for t in ts] for h in units],int)
    return f['mean'],f['cov'],meta,times,schedules


def configs():
    for width in (1,2):
        for pool in (0,.6,1):
            for ridge in (.04,.4,1.5):
                for correct in (0,.6,1):
                    for kernel in (0,1):
                        yield (width,pool,ridge,correct,8,kernel)


def error(pred,real,cultures):
    sample=((pred-real)**2).mean(1)
    return {str(c):float(sample[cultures==c].mean()) for c in np.unique(cultures)}


def select(study):
    xs,noise,meta,times,spl=data(study)
    agg={}; selections={}
    for j in range(len(times)-2):
        phases=[j,j+1,j+2]
        v=spl(phases,'val')
        tr0=spl(phases[:2],'train');tr1=spl(phases[1:],'train');tr=spl(phases,'train')
        score={}
        def add(family,key,score_dict):
            value=np.mean(list(score_dict.values()))
            if family not in score or value<score[family][0]:
                score[family]=[float(value),key]
        for c in configs():
            first=Step(xs[tr0[:,0]],xs[tr0[:,1]],noise[tr0[:,0]],c)
            second=Step(xs[tr1[:,0]],xs[tr1[:,1]],noise[tr1[:,0]],c)
            middle=first.predict(xs[v[:,0]],True)
            for label,yp in [('two',second.predict(middle,False)),('direct moments',Step(xs[tr[:,0]],xs[tr[:,2]],noise[tr[:,0]],c).predict(xs[v[:,0]],True))]:
                errs=error(yp[:,:,0],xs[v[:,2],:,0],meta[v[:,0],2])
                if label=='two':
                    fam=('corrected two' if c[3] else 'ordinary two') if c[0]==2 else 'mean-only two'
                    add(fam,c,errs)
                    if c[0]==2 and c[3]:
                        add('repeat observation',c,error(second.predict(middle,True)[:,:,0],xs[v[:,2],:,0],meta[v[:,0],2]))
                else:
                    add(label,c,errs)
        for kind in ('linear','rbf'):
            for lam in (.025,.1,.4,1.6,6.4):
                yp=Direct(xs[tr[:,0]],xs[tr[:,2]],kind,lam).predict(xs[v[:,0]])
                add('direct kernel',[kind,lam],error(yp[:,:,0],xs[v[:,2],:,0],meta[v[:,0],2]))
        # Shrink individual residual once; no train-group-specific test offsets.
        avg0,avg2=xs[tr[:,0],:,0].mean(0),xs[tr[:,2],:,0].mean(0)
        for gain in (0,.1,.25,.5,.75,1):
            yp=avg2+gain*(xs[v[:,0],:,0]-avg0)
            add('persistence',gain,error(yp,xs[v[:,2],:,0],meta[v[:,0],2]))
        selections[str(j)]=score
    Path(study+'-lock.json').write_text(json.dumps(selections,indent=2))
    print('locked',study,selections,flush=True)


def freeze(study):
    xs,noise,meta,times,spl=data(study)
    out={}
    for key,config in json.loads(Path(study+'-lock.json').read_text()).items():
        j=int(key)
        phases=[j,j+1,j+2]
        te=spl(phases,'test'); tr=spl(phases,'train')
        l,r=spl(phases[:2],'train'),spl(phases[1:],'train')
        x=xs[te[:,0]]
        p={}
        for name,(_,c) in config.items():
            if name=='persistence':
                p[name]=xs[tr[:,2],:,0].mean(0)+c*(x[:,:,0]-xs[tr[:,0],:,0].mean(0))
            elif name=='direct kernel':
                p[name]=Direct(xs[tr[:,0]],xs[tr[:,2]],*c).predict(x)[:,:,0]
            elif name=='direct moments':
                p[name]=Step(xs[tr[:,0]],xs[tr[:,2]],noise[tr[:,0]],c).predict(x,True)[:,:,0]
            else:
                a=Step(xs[l[:,0]],xs[l[:,1]],noise[l[:,0]],c)
                b=Step(xs[r[:,0]],xs[r[:,1]],noise[r[:,0]],c)
                mid=a.predict(x,True)
                p[name]=b.predict(mid,name=='repeat observation')[:,:,0]
                if name=='corrected two':
                    # Keep the own starting deviation, add only the common displacement.
                    base=a.end+x[:,:,:c[0]]-a.start
                    delta=mid-base
                    p['skip']=b.predict(base,False)[:,:,0]
                    p['first']=mid[:,:,0]
                    p['first skip']=base[:,:,0]
                    own_filtered=np.einsum('ngi,gij->ngj',(x[:,:,:c[0]]-a.start)/a.scale,a.filter)*a.scale
                    base_filtered=a.end+own_filtered
                    p['skip matched filter']=b.predict(base_filtered,False)[:,:,0]
                    p['common']=np.broadcast_to(b.end[:,0],p[name].shape)
                    # An admissible swap is always within the same known protocol and culture.
                    pair_i=[];swaps=[]
                    groups=meta[te[:,0],2]; donors=meta[te[:,0],3]
                    for i in range(len(te)):
                        choices=np.flatnonzero((groups==groups[i])&(donors!=donors[i]))
                        if len(choices):
                            alt=b.predict(base[i:i+1]+delta[choices],False)[:,:,0]
                            for item in alt:
                                pair_i.append(i);swaps.append(item)
                    p['swap']=np.stack(swaps);p['swap_index']=np.array(pair_i)
                    p['base-latent']=base;p['first-latent']=mid
        for label,v in p.items():
            out[key+'/'+label]=v
        out[key+'/rows']=te
    np.savez_compressed(study+'-blind.npz',**out)
    Path(study+'-blind.sha256').write_text(hashlib.sha256(Path(study+'-blind.npz').read_bytes()).hexdigest())


def evaluate(study):
    xs,noise,meta,times,spl=data(study)
    config=json.loads(Path(study+'-lock.json').read_text())
    preds=np.load(study+'-blind.npz');all_errors={};visits={}
    per={}
    for key,params in config.items():
        base=key+'/'
        rows=preds[base+'rows'];g=meta[rows[:,0],2]
        for name in list(params)+['skip','skip matched filter','common','first','first skip','swap']:
            y=xs[rows[:,1 if name.startswith('first') else 2],:,0];p=preds[base+name]
            if name=='swap':
                idx=preds[base+'swap_index']; v=((p-y[idx])**2).mean(1)
                e=np.array([v[idx==i].mean() if np.any(idx==i) else np.nan for i in range(len(y))])
            else:
                e=((p-y)**2).mean(1)
            for unit in np.unique(g):
                vals=e[g==unit]; vals=vals[np.isfinite(vals)]
                if len(vals):
                    per.setdefault(name,{}).setdefault(str(unit),[]).append(float(vals.mean()))
        visits[key]={'trajectories':len(rows),'cultures':len(set(g)),'timing_hours':[int(times[int(key)+t]) for t in range(3)]}
    result={'study':study,'measured_genes':xs.shape[1],'test_windows':visits,'culture_rmse':{},
            'rmse_equal_culture':{},'half_deviation_rms':float(np.sqrt(np.mean(np.load(study+'-bags.npz')['half'][...,:1]**2)))}
    for name,groups in per.items():
        result['culture_rmse'][name]={g:float(np.sqrt(np.mean(v))) for g,v in groups.items()}
        result['rmse_equal_culture'][name]=float(np.sqrt(np.mean([np.mean(v) for v in groups.values()])))
    Path(study+'-summary.json').write_text(json.dumps(result,indent=2))
    print(study,result['rmse_equal_culture'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        for panel in ('Cuomo','Jerber'):
            {'select':select,'freeze':freeze,'score':evaluate}[sys.argv[1]](panel)
