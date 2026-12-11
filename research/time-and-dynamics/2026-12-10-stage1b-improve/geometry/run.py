"""Training-side geometry priors for culture-held-out two-step RNA prediction."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
import h5py

LEVELS = np.array([.1, .3, .5, .7, .9])
ALPHAS = (.0003, .003, .03, .3)
STRENGTHS = (0., .25, .5, .75, 1.)
MODES = ('common','full','iso','global','retina','local','wrong','random','refresh','gated')
PERM = np.random.default_rng(703).permutation(32)


def quant(x):
    return np.quantile(x, LEVELS, axis=0).T.flatten()


def lift(cloud, change):
    """Map changes at marginal quantiles to cells at the corresponding empirical rank."""
    ranks = (rankdata(cloud, axis=0, method='average')-.5)/len(cloud)
    changes = change.reshape(-1,len(LEVELS))
    return np.stack([np.interp(ranks[:,k],LEVELS,values) for k,values in enumerate(changes)],axis=1)


def external_cells(path, genes):
    rng = np.random.default_rng(101)
    with h5py.File(path) as f:
        raw, var = f['raw/X'],f['raw/var']
        ids = var[var.attrs['_index']].asstr()[:]
        index = {k:i for i,k in enumerate(ids)}
        present = np.array([g in index for g in genes])
        cols = [index[g] for g in genes[present]]
        primary = f['obs/is_primary_data'][:].astype(bool)
        ptr = raw['indptr'][:]
        rows, cells = [], []
        for b in np.sort(rng.choice(len(primary)//256,min(64,len(primary)//256),replace=False)):
            i = 256*b
            lo,hi = ptr[[i,i+256]]
            mat = csr_matrix((raw['data'][lo:hi],raw['indices'][lo:hi],ptr[i:i+257]-lo),shape=(256,len(ids)))
            use = np.flatnonzero(primary[i:i+256])
            take = rng.choice(use,min(64,len(use)),replace=False)
            mat = mat[take]
            total = np.asarray(mat.sum(1)).flatten()
            kept = total>0
            x = np.zeros((kept.sum(),len(genes)))
            x[:,present] = np.log1p(mat[kept][:,cols].toarray()*10000./total[kept,None])
            rows.extend(i+take[kept]); cells.extend(x)
    return np.asarray(cells),present,np.asarray(rows)


def basis(x):
    xc = x-x.mean(0)
    return np.linalg.eigh(xc.T@xc)[1][:,-8:]


class Atlas:
    def __init__(self, ref):
        rng = np.random.default_rng(702)
        anchors = ref[rng.choice(len(ref),min(256,len(ref)),replace=False)]
        self.tree = cKDTree(anchors)
        _,neighbors = cKDTree(ref).query(anchors,k=min(96,len(ref)))
        self.axes = np.stack([basis(ref[ix]) for ix in neighbors])
        self.global_axes = basis(ref)
        self.wrong = rng.permutation(len(anchors))
        self.anchors = anchors

    def project(self, mode, x, v):
        if mode=='global':
            return (v@self.global_axes)@self.global_axes.T
        ids = self.tree.query(x,k=1)[1]
        axes = self.axes[self.wrong[ids] if mode=='wrong' else ids]
        if mode=='random':
            axes = axes[:,PERM,:]
        return np.einsum('ndk,nk->nd',axes,np.einsum('ndk,nd->nk',axes,v))


def fit(a, ids, ends, hours, x, y, alpha):
    groups,t = a['group_id'][ids],a['source_time_hours'][ids]/24
    changes = y[ends]-x[ids]
    tags = list(zip(t,hours))
    w = np.array([1/np.sum(groups==g) for g in groups]);w /= w.sum()
    ref = {}
    for tag in set(tags):
        ix = np.array([u==tag for u in tags])
        ref[tag] = np.average(changes[ix],axis=0,weights=w[ix])
    residual = changes - np.array([ref[tag] for tag in tags])
    mean = w@x[ids]
    scale = np.maximum(np.sqrt(w@((x[ids]-mean)**2)),.15)
    feat = np.c_[np.ones(len(ids)),np.log1p(t),np.log1p(hours),(x[ids]-mean)/scale/np.sqrt(x.shape[1])]
    beta = np.linalg.solve((feat.T*w)@feat+alpha*np.eye(feat.shape[1]),(feat.T*w)@residual)
    return mean,scale,beta,ref


class Predictor:
    def __init__(self, a, params, atlas, retina):
        self.t = a['source_time_hours']/24
        self.h = a['elapsed_hours']/24
        self.mean,self.scale,self.beta,self.ref = params
        self.atlas = atlas
        self.retina = retina

    def step(self, z, i, mode, gain, mix=1., duration=None):
        h = self.h[i] if duration is None else duration
        base = self.ref[self.t[i],h]
        q = quant(z)
        f = np.r_[1.,np.log1p(self.t[i]),np.log1p(h),(q-self.mean)/self.scale/np.sqrt(len(q))]
        r = f@self.beta
        common = lift(z,base); v = lift(z,r)
        if mode=='common':
            return np.maximum(z+common,0)
        if mode in ('full','iso') or mix==0:
            return np.maximum(z+common+gain*v,0)
        atlas = self.retina if mode=='retina' else self.atlas
        if mode=='refresh':
            p = atlas.project('local',z,v)
            mid = np.maximum(z+.5*(common+gain*v+mix*(1-gain)*p),0)
            new_p = atlas.project('local',mid,v)
            return np.maximum(mid+.5*(common+gain*v+mix*(1-gain)*new_p),0)
        p = atlas.project(mode,z,v)
        return np.maximum(z+common+gain*v+mix*(1-gain)*p,0)


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    keys='split group_id background_id trajectory_id step_index source_id target_id source_time_hours elapsed_hours feature_names source_observed target_observed source_canonical_donor_id'.split()
    with np.load(args.data) as f:
        a = {k:f[k] for k in keys}
        train = a['split']=='train'
        observed = (a['source_observed'][train]&a['target_observed'][train]).all(0)
        genes = np.sort(np.random.default_rng(406).choice(np.flatnonzero(observed),32,replace=False))
        clouds = {}
        for k in ('source','target'):
            bags = f[k+'_x'][:,:,genes]
            clouds[k] = [np.asarray(b[m],dtype=float) for b,m in zip(bags,f[k+'_valid'])]
    z,goal = clouds['source'],clouds['target']
    x,y = np.stack([quant(c) for c in z]),np.stack([quant(c) for c in goal])
    h = a['elapsed_hours']/24
    groups,role = a['group_id'],a['split']
    ext,mask,rows = external_cells(args.atlas,a['feature_names'][genes])
    if mask.sum()<8:
        raise ValueError('external atlas lacks frozen panel genes: '+str(a['feature_names'][genes][~mask]))
    retina = Atlas(ext)
    curves, results = {}, {}
    weights={'genes':genes,'external_rows':rows,'external_observed':mask,'retina_axes':retina.axes,'retina_anchors':retina.anchors}
    outputs = {'genes':genes,'levels':LEVELS}
    for study in sorted(set(a['background_id'])):
        study_rows = a['background_id']==study
        tr = np.flatnonzero(study_rows&train)
        for hold in ('val','test'):
            assert set(groups[tr]).isdisjoint(groups[study_rows&(role==hold)])
            assert set(a['source_canonical_donor_id'][tr]).isdisjoint(a['source_canonical_donor_id'][study_rows&(role==hold)])
        # Discard time labels and deduplicate repeated observation IDs before using training cells.
        ref_clouds = {}
        for i in tr:
            ref_clouds[a['source_id'][i]] = z[i]
            ref_clouds[a['target_id'][i]] = goal[i]
        same = np.concatenate(list(ref_clouds.values()))
        sampled = np.random.default_rng(701).choice(len(same),min(len(same),4096),replace=False)
        same = same[sampled]
        atlas = Atlas(same)
        weights.update({study+'_refcells':same,study+'_anchors':atlas.anchors,study+'_axes':atlas.axes,study+'_global':atlas.global_axes})
        all_pairs = []
        for trajectory in np.unique(a['trajectory_id'][study_rows]):
            ix = np.flatnonzero(study_rows&(a['trajectory_id']==trajectory))
            ix = ix[np.argsort(a['step_index'][ix])]
            assert np.all(a['target_id'][ix[:-1]]==a['source_id'][ix[1:]])
            all_pairs.extend(zip(ix[:-1],ix[1:]))
        pairs=np.array(all_pairs)
        def evalset(sp):
            return pairs[role[pairs[:,0]]==sp]
        def score(pred, ix):
            errs = np.sqrt(np.mean((pred-y[ix[:,1]])**2,axis=1))
            labs=groups[ix[:,0]]
            by={str(u):float(np.mean(errs[labs==u])) for u in np.unique(labs)}
            return float(np.mean(list(by.values()))),by
        def predict(model, mode, gain, mix, ix, audit='own'):
            first,last=ix.T
            mids=[model.step(z[i],i,mode,gain,mix) for i in first]
            if audit=='direct':
                return np.stack([quant(model.step(z[i],i,mode,gain,mix,h[i]+h[j])) for i,j in ix])
            if audit=='skip':
                mids=[model.step(z[i],i,'common',0.) for i in first]
            if audit=='measured':
                mids=[z[j] for j in last]
            if audit in ('swap','remap'):
                delta = np.stack([quant(v)-x[i] for v,i in zip(mids,first)])
                pools=[]
                for k,(i,j) in enumerate(ix):
                    others = np.flatnonzero((a['source_time_hours'][first]==a['source_time_hours'][i])&(groups[first]!=groups[i])&(h[first]==h[i]))
                    sel = [k] if audit=='remap' else others
                    if not len(sel): raise ValueError('no valid swap candidates')
                    rows = np.stack([quant(model.step(np.maximum(z[i]+lift(z[i],delta[n]),0),j,mode,gain,mix)) for n in sel])
                    pools.append(rows)
                return pools
            return np.stack([quant(model.step(v,j,mode,gain,mix)) for v,j in zip(mids,last)])
        def direct_pred(model,gain,ix):
            return np.stack([quant(model.step(z[i],i,'iso',gain,0,h[i]+h[j])) for i,j in ix])
        dev = evalset('val'); test = evalset('test')
        cohort_results={}
        def train_subset(ids,label,full):
            mdl_cache={}
            direct_cache={}
            tr_pairs = pairs[np.isin(pairs[:,0],ids)]
            for alpha in ALPHAS:
                pars=fit(a,ids,ids,h[ids],x,y,alpha)
                mdl_cache[alpha] = Predictor(a,pars,atlas,retina)
                first,last=tr_pairs.T
                longpars=fit(a,first,last,h[first]+h[last],x,y,alpha)
                direct_cache[alpha] = Predictor(a,longpars,atlas,retina)
                for kind,pp in (('local',pars),('direct',longpars)):
                    name=f'{study}_{label}_{alpha}_{kind}'
                    weights[name+'_mean'],weights[name+'_scale'],weights[name+'_beta']=pp[:3]
                    tags=sorted(pp[3]); weights[name+'_schedules']=tags; weights[name+'_common']=np.stack([pp[3][u] for u in tags])
            # Pick alpha once for the open-loop baseline. Subsequent geometry trials share the fitted transition.
            opts=[]
            for alpha,model in mdl_cache.items():
                for gain in STRENGTHS:
                    p=predict(model,'iso',gain,0,dev)
                    opts.append((score(p,dev)[0],alpha,gain))
            _,alpha,gain=min(opts)
            model=mdl_cache[alpha]
            opts=[(score(direct_pred(m,g,dev),dev)[0],aa,g) for aa,m in direct_cache.items() for g in STRENGTHS]
            _,ad,gd=min(opts)
            local_sweeps=[]
            for mix in (0.,.5,1.):
                p=predict(model,'local',gain,mix,dev)
                local_sweeps.append((score(p,dev)[0],mix))
            _,gate=min(local_sweeps)
            modes=MODES if full else ('iso','local','gated')
            def config(mode):
                return ('local' if mode=='gated' else mode,0. if mode=='common' else (1. if mode=='full' else gain),gate if mode=='gated' else 1.)
            result={'groups':sorted(set(groups[ids])),'alpha':alpha,'gain':gain,'geometry_mix':gate,'direct_alpha':ad,'direct_gain':gd,'scores':{}}
            for sp,ix in [('val',dev),('test',test)]:
                outputs[f'{study}_{label}_{sp}_pairs']=ix
                for mode in (*modes,'direct'):
                    p=direct_pred(direct_cache[ad],gd,ix) if mode=='direct' else predict(model,*config(mode),ix)
                    value,by=score(p,ix)
                    result['scores'][f'{sp}/{mode}']={'score':value,'groups':by}
                    outputs[f'{study}_{label}_{sp}_{mode}']=p
            if full:
                result['audits']={}
                for mode in ('iso','local','gated'):
                    for audit in ('skip','measured','remap','swap'):
                        p=predict(model,*config(mode),test,audit)
                        if audit in ('remap','swap'):
                            allerr=[]
                            for k,(pred,(_,j)) in enumerate(zip(p,test)):
                                outputs[f'{study}_{label}_test_{mode}_{audit}_{k}']=pred
                                allerr.append(np.sqrt(((pred-y[j])**2).mean(1)).mean())
                            labs=groups[test[:,0]]
                            value=float(np.mean([np.mean(np.array(allerr)[labs==v]) for v in np.unique(labs)]))
                        else:
                            value=score(p,test)[0]
                            outputs[f'{study}_{label}_test_{mode}_{audit}']=p
                        result['audits'][f'{mode}/{audit}']=value
            return result
        cohort_results=train_subset(tr,'all',True)
        results[study]=cohort_results
        curve={}
        units=np.unique(groups[tr])
        required=set(zip(a['source_time_hours'][tr],h[tr]))
        for n in sorted({max(2,len(units)//3),max(3,2*len(units)//3)}):
            seeds=[]
            for s in range(200):
                selected=tuple(sorted(np.random.default_rng(1100+s).choice(units,n,replace=False)))
                subset=tr[np.isin(groups[tr],selected)]
                if any(tuple(q['groups'])==selected for q in seeds) or set(zip(a['source_time_hours'][subset],h[subset]))!=required:continue
                seeds.append(train_subset(subset,f'{n}_{s}',False))
                if len(seeds)==3:break
            curve[str(n)]=seeds
        curves[study]=curve
        print(study,cohort_results['gain'],cohort_results['geometry_mix'],{k:round(v['score'],5) for k,v in cohort_results['scores'].items() if k.startswith('test/')},flush=True)
        with (args.out/'summary.json').open('w') as f: json.dump({'full':results,'curve':curves},f,indent=1)
        np.savez_compressed(args.out/'predictions.npz',**outputs)
        np.savez_compressed(args.out/'weights.npz',**weights)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--atlas',required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())

