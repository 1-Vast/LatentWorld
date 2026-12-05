"""Strict fixed-gene-universe, variable observed panel NPZ contract.
All values are preprocessed log-expression, NOT raw counts. Conditions are abstract
exogenous covariates. Missing entries may contain NaN; measured entries may not.
One archive = one endpoint protocol. IDs are audit metadata, never model inputs.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch

ROLES=('train','val','test')
EVENTS=('natural','apply','continue','withdraw')
QUERY_SOURCE_IDS=('dataset_id','source_sample_id','source_id')


def ordered_paths(d,n):
    """Group consecutive observed edges or ordered source-only query conditions."""
    ids=textvec(d['trajectory_id'],'trajectory_id',n)
    step=d['step_index']
    if step.shape!=(n,) or step.dtype.kind not in 'iu':
        raise ValueError('step_index must be an integer vector')
    grouped={}
    for i,key in enumerate(ids):
        grouped.setdefault(key,[]).append(i)
    result=[]
    for key,rows in grouped.items():
        ix=np.asarray(sorted(rows,key=lambda i:step[i]))
        if not np.array_equal(step[ix],np.arange(len(ix))):
            raise ValueError(f'{key}: steps must be unique and consecutive from zero')
        if 'split' in d:
            if any(len(set(d[k][ix]))!=1 for k in ('split','group_id','background_id')):
                raise ValueError(f'{key}: trajectory crosses split, group or background')
            sources,targets=d['source_id'][ix],d['target_id'][ix]
            if not np.array_equal(targets[:-1],sources[1:]) or len(set([sources[0],*targets]))!=len(ix)+1:
                raise ValueError(f'{key}: trajectory requires linked, distinct observed populations')
        result.append(ix)
    return result

def textvec(a,name,n=None):
    a=np.asarray(a)
    if a.ndim!=1 or a.dtype.kind!='U' or (n is not None and len(a)!=n) or np.any(np.char.str_len(a)==0):
        raise ValueError(f'{name}: expected nonempty Unicode vector')
    return a

def scalar(a,name):
    a=np.asarray(a)
    if a.shape!=() or a.dtype.kind!='U' or not str(a.item()): raise ValueError(name)
    return str(a.item())

def disjoint(ids,splits,name):
    sets=[set(ids[splits==s].tolist()) for s in ROLES]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)): raise ValueError(f'{name} overlaps splits')

def observed_rows(d,prefix,rows):
    """Expand compact per-population panels only for requested rows."""
    o=d[prefix+'_observed'][rows]; v=d[prefix+'_valid'][rows]
    if d[prefix+'_observed'].ndim==2:
        o=o[...,None,:]&v[...,None]
    return o

def check_cloud(d,prefix):
    x=d[prefix+'_x']; v=d[prefix+'_valid']; o=d[prefix+'_observed']
    if x.ndim!=3 or x.dtype.kind!='f' or v.shape!=x.shape[:2] or v.dtype!=np.bool_ or not v.any(1).all(): raise ValueError(prefix+' cloud shape/valid')
    if o.dtype!=np.bool_ or o.shape not in (x.shape,(x.shape[0],x.shape[-1])): raise ValueError(prefix+' observed shape')
    # Check bounded chunks so directory-backed arrays stay out of RAM.
    for i in range(0,len(x),16):
        sl=slice(i,i+16); m=observed_rows(d,prefix,sl); vv=v[sl]; xx=x[sl]
        if (m&~vv[...,None]).any() or not m[vv].any(1).all() or not np.isfinite(xx[m]).all(): raise ValueError(prefix+' observed expression')
    return x,v,o

class Archive:
    def __init__(self,path,kind):
        self.path=Path(path); self.kind=kind
        if self.path.is_dir():
            files=sorted(self.path.glob('*.npy'))
            if not files: raise ValueError('empty NPY archive directory')
            self.data={p.stem:np.load(p,mmap_mode='r',allow_pickle=False) for p in files}
        else:
            with np.load(self.path,allow_pickle=False) as f: self.data={k:f[k] for k in f.files}
        d=self.data
        x,v,o=check_cloud(d,'source'); self.n,self.cells,self.genes=x.shape
        self.features=textvec(d['feature_names'],'feature_names',self.genes)
        if len(set(self.features))!=self.genes: raise ValueError('duplicate gene identifiers')
        self.expression_unit=scalar(d['expression_unit'],'expression_unit')
        self.observation_unit=scalar(d.get('observation_unit',np.array('cell')),'observation_unit')
        if self.observation_unit not in ('cell','spot','population_mean'): raise ValueError('unknown observation_unit')
        if self.observation_unit=='population_mean' and not (v.sum(1)==1).all():
            raise ValueError('one summary vector per population_mean observation')
        self.species=scalar(d.get('species',np.array('unspecified')),'species')
        self.normalization_target_sum=None
        if 'normalization_target_sum' in d:
            ns=np.asarray(d['normalization_target_sum'])
            if ns.shape!=() or ns.dtype.kind not in 'fi' or not np.isfinite(ns) or float(ns)<=0: raise ValueError('normalization_target_sum must be a positive finite scalar')
            self.normalization_target_sum=float(ns)
        if self.expression_unit!='log1p_normalized': raise ValueError('expected log1p_normalized; explicit upstream transformation required')
        if kind not in ('static','endpoint','query'): raise ValueError(kind)
        if kind!='query':
            self.splits=textvec(d['split'],'split',self.n); self.groups=textvec(d['group_id'],'group_id',self.n); self.sources=textvec(d['source_id'],'source_id',self.n)
            if set(self.splits)!=set(ROLES): raise ValueError('all three splits required')
            disjoint(self.groups,self.splits,'biological group'); disjoint(self.sources,self.splits,'source population')
            registry={}
            for src,grp in zip(self.sources,self.groups):
                if src in registry and registry[src]!=grp: raise ValueError('source reused under different biological group')
                registry[src]=grp
        if kind=='static':
            if any(k.startswith(('target_','action_')) or k in ('intensity','active') for k in d): raise ValueError('static archive cannot contain endpoint/action targets')
        if kind=='endpoint':
            y,w,p=check_cloud(d,'target')
            if self.observation_unit=='population_mean' and not (w.sum(1)==1).all():
                raise ValueError('one summary vector per population_mean target')
            if y.shape[0]!=self.n or y.shape[-1]!=self.genes: raise ValueError('target schema')
            # Within an endpoint pair, all valid cells must use the same measured panel.
            # We reject different source/target panels; otherwise assay shifts can mimic effects.
            for i in range(self.n):
                om=observed_rows(d,'source',i)[v[i]]; pm=observed_rows(d,'target',i)[w[i]]; panel=om[0]
                if not (om==panel).all() or not (pm==panel).all(): raise ValueError('endpoint needs matched measured gene panel')
            self.target_ids=textvec(d['target_id'],'target_id',self.n)
            disjoint(self.target_ids,self.splits,'target population')
            registry={}
            for i in range(self.n):
                for id_ in (self.sources[i],self.target_ids[i]):
                    key=(self.splits[i],self.groups[i]);
                    if id_ in registry and registry[id_]!=key: raise ValueError('population identity crosses groups/splits')
                    registry[id_]=key
            self.protocol=scalar(d['protocol'],'protocol')
            if self.protocol not in ('group','cold_condition','cold_family','cold_context','joint'): raise ValueError('protocol')
            for key in ('condition_id','family_id','background_id'):
                textvec(d[key],key,self.n)
            for key,protocols in [('condition_id',('cold_condition','cold_family','joint')),('family_id',('cold_family','joint')),('background_id',('cold_context','joint'))]:
                if self.protocol in protocols:
                    active=d['active']
                    if active.shape!=(self.n,) or active.dtype!=np.bool_: raise ValueError('active shape/dtype')
                    select=active if key in ('condition_id','family_id') else np.ones(self.n,bool)
                    disjoint(d[key][select],self.splits[select],key)
        if kind in ('endpoint','query'):
            self.source_kind=scalar(d['source_kind'],'source_kind')
            if self.source_kind not in ('pretreatment','contemporaneous_control'): raise ValueError('source_kind')
            self.endpoint_label=scalar(d['endpoint_label'],'endpoint_label')
            self.dose_unit=scalar(d.get('dose_unit',np.array('abstract')),'dose_unit')
            if self.dose_unit not in ('uM','abstract','relative','ng_per_mL'): raise ValueError('unsupported dose_unit; convert explicitly upstream')
            a=d['active']; intensity=d['intensity']
            if a.shape!=(self.n,) or a.dtype!=np.bool_ or intensity.shape!=(self.n,) or intensity.dtype.kind!='f' or not np.isfinite(intensity).all() or (intensity<0).any() or (intensity[~a]!=0).any(): raise ValueError('invalid recorded intensity/active')
            if 'event' in d:
                event=d['event']
                if (event.shape!=(self.n,) or event.dtype.kind not in 'iu' or
                        not np.isin(event,np.arange(len(EVENTS))).all() or not np.array_equal(np.isin(event,[1,2]),a)):
                    raise ValueError('event must match active: natural/apply/continue/withdraw = 0/1/2/3')
            if 'elapsed_hours' in d:
                hours=d['elapsed_hours']
                if 'event' not in d or hours.shape!=(self.n,) or hours.dtype.kind not in 'fiu' or not np.isfinite(hours).all() or (hours<=0).any():
                    raise ValueError('elapsed_hours needs events and positive finite recorded intervals')
            if 'source_time_hours' in d:
                t=d['source_time_hours']
                if ('event' not in d or t.shape!=(self.n,) or t.dtype.kind not in 'ifu'
                        or np.isinf(t).any() or (t<0).any()):
                    raise ValueError('source_time_hours needs events and nonnegative hours or NaN for unknown')
            self.trajectories=[]
            if 'trajectory_id' in d or 'step_index' in d:
                if not {'trajectory_id','step_index','event'}<=d.keys():
                    raise ValueError('ordered trajectories require trajectory_id, step_index and event')
                self.trajectories=ordered_paths(d,self.n)
                if 'source_time_hours' in d:
                    if kind=='endpoint' and 'elapsed_hours' in d:
                        d['source_time_hours']=np.array(d['source_time_hours'],dtype=float,copy=True)
                    for path in self.trajectories:
                        t=d['source_time_hours'][path]
                        if kind=='query':
                            if not np.all(np.isnan(t[1:]) | (t[1:]==t[0])):
                                raise ValueError('a query may supply only its original source_time_hours')
                        elif 'elapsed_hours' in d:
                            origin=None
                            for j,row in enumerate(path):
                                if np.isfinite(t[j]):
                                    if origin is not None and not np.isclose(t[j],origin,rtol=1e-6,atol=1e-5):
                                        raise ValueError('source_time_hours is inconsistent with linked elapsed_hours')
                                    origin=t[j]
                                elif origin is not None:
                                    # A sampled training window can start at this boundary.
                                    d['source_time_hours'][row]=origin
                                if origin is not None:
                                    origin+=d['elapsed_hours'][row]
            self.action_blocks={}
            self.action_names={}
            self.action_version=scalar(d['action_version'],'action_version')
            for key in sorted(d):
                if key.startswith('action_') and key.endswith('_x'):
                    name=key[7:-2]; f=d[key]; m=d['action_'+name+'_mask']
                    if f.ndim!=2 or f.shape[0]!=self.n or f.dtype.kind!='f' or m.shape!=f.shape or m.dtype!=np.bool_ or not np.isfinite(f[m]).all(): raise ValueError('action feature block '+name)
                    names=textvec(d['action_'+name+'_names'],name,f.shape[1]);
                    if len(set(names))!=len(names): raise ValueError('duplicate action feature name')
                    self.action_blocks[name]=f.shape[1]; self.action_names[name]=names.tolist()
            if not self.action_blocks and ('event' not in d or (d['event']!=0).any()):
                raise ValueError('no action blocks')
            present=np.zeros(self.n,bool)
            for k in self.action_blocks: present|=d['action_'+k+'_mask'].any(1)
            if (a&~present).any(): raise ValueError('active condition without observed descriptors')
            if kind=='endpoint' and self.protocol in ('cold_condition','cold_family','joint'):
                # Detect exact aliases independently of optional sample-level masks.
                sig=[]
                for i in range(self.n):
                    h=hashlib.sha256()
                    for k in self.action_blocks:
                        m=d['action_'+k+'_mask'][i]; f=d['action_'+k+'_x'][i]
                        h.update(m.tobytes()); h.update(np.asarray(np.where(m,f,0),np.float32).tobytes())
                    sig.append(h.hexdigest())
                disjoint(np.asarray(sig)[a],self.splits[a],'active descriptor alias')
        self.context_dim=self._view('context',(self.n,)); self.paired_dim=self._view('paired',(self.n,self.cells))
        self.group_aux_dim=self._view('group_aux',(self.n,))
        group_keys={'source_stratum','group_aux_stratum','group_aux_source_id'}
        if self.group_aux_dim or group_keys & d.keys():
            if kind!='static' or not self.group_aux_dim or not group_keys<=d.keys():
                raise ValueError('group auxiliary labels require a static archive, source and auxiliary strata and auxiliary source IDs')
            if self.paired_dim and not np.array_equal(d['paired_names'],d['group_aux_names']):
                raise ValueError('cell and group auxiliary feature names must match in order')
            active=d['group_aux_mask'].any(1)
            for key in group_keys:
                if d[key].shape!=(self.n,) or d[key].dtype.kind!='U':
                    raise ValueError('invalid group auxiliary identity: '+key)
                textvec(d[key][active],key)
            if not np.array_equal(d['source_stratum'][active],d['group_aux_stratum'][active]):
                raise ValueError('group auxiliary target belongs to a different declared stratum')
            ids=d['group_aux_source_id'][active]
            disjoint(ids,self.splits[active],'group auxiliary measurement source')
            # Rows may reuse a measured marginal from the same window, including
            # in multiple RNA libraries. Its declared window and measurements must agree.
            reference={}
            for i in np.flatnonzero(active):
                key=d['group_aux_source_id'][i]
                j=reference.setdefault(key,i)
                observed=d['group_aux_mask'][i]
                if (d['source_stratum'][i]!=d['source_stratum'][j] or not np.array_equal(observed,d['group_aux_mask'][j])
                        or not np.array_equal(d['group_aux_x'][i,observed],d['group_aux_x'][j,observed])):
                    raise ValueError('inconsistent repeated group auxiliary measurement source')
        if 'coords' in d:
            c=d['coords']; cv=d.get('coord_valid',v)
            if c.shape[:2]!=v.shape or c.ndim!=3 or c.shape[-1] not in (2,3) or c.dtype.kind!='f' or cv.shape!=v.shape or cv.dtype!=np.bool_: raise ValueError('source coordinates')
            for i in range(0,self.n,16):
                sl=slice(i,i+16); cm=cv[sl]; vv=v[sl]
                if (cm&~vv).any() or not np.isfinite(c[sl][cm]).all(): raise ValueError('source coordinates')
                if ((cm.sum(1)>0)&(cm.sum(1)!=vv.sum(1))).any(): raise ValueError('whole patch coordinates or none; do not fabricate partial graph')
                # Comparable fixed module means require one measured gene panel per spatial patch.
                om=observed_rows(d,'source',sl)
                for j in np.flatnonzero(cm.any(1)):
                    panel=om[j,vv[j]]
                    if not (panel==panel[0]).all(): raise ValueError('spatial patch requires a consistent measured gene panel')
            unit=scalar(d.get('coordinate_unit',np.array('unspecified')),'coordinate_unit')
            if unit not in ('micrometer','pixel','array_index','abstract','unspecified'): raise ValueError('coordinate_unit')
        elif 'coord_valid' in d: raise ValueError('coord_valid without coords')
        if 'target_coords' in d:
            if kind!='endpoint': raise ValueError('target coordinates are labels for endpoint training only')
            tc=d['target_coords']; tv=d['target_valid']; tcv=d.get('target_coord_valid',tv)
            if tc.shape[:2]!=tv.shape or tc.ndim!=3 or tc.shape[-1] not in (2,3) or tcv.shape!=tv.shape or tcv.dtype!=np.bool_: raise ValueError('target coordinates shape/mask')
            if (tcv&~tv).any() or not np.isfinite(tc[tcv]).all(): raise ValueError('invalid target coordinates')
            if ((tcv.sum(1)>0)&(tcv.sum(1)!=tv.sum(1))).any(): raise ValueError('target spatial patch must be intact')
        elif 'target_coord_valid' in d: raise ValueError('target_coord_valid without target_coords')
        if 'program_matrix' in d:
            pm=d['program_matrix']
            if pm.ndim!=2 or pm.shape[0]!=self.genes or pm.shape[1]<1 or pm.dtype.kind!='f' or not np.isfinite(pm).all() or (np.abs(pm).sum(0)==0).any(): raise ValueError('program_matrix [genes,programs] with nonempty finite columns')
            names=textvec(d['program_names'],'program_names',pm.shape[1])
            if len(set(names))!=len(names): raise ValueError('duplicate program_names')
            scalar(d['program_source'],'program_source')
        if kind=='query':
            allowed={'source_x','source_valid','source_observed','feature_names','expression_unit','source_kind','endpoint_label','active','intensity','action_version','coords','coord_valid','context_x','context_mask','context_names','paired_x','paired_mask','paired_names','query_id','observation_unit','species','coordinate_unit','dose_unit','condition_id','family_id','background_id','program_matrix','program_names','program_source','gene_groups','source_sample_id','control_id','dataset_id','release','source_url','license','source_id','donor_id','section_id'}
            allowed.add('normalization_target_sum')
            allowed.update(('event','elapsed_hours','source_time_hours','trajectory_id','step_index','source_canonical_donor_id','donor_identity_source'))
            for k in self.action_blocks: allowed|={f'action_{k}_x',f'action_{k}_mask',f'action_{k}_names'}
            if set(d)-allowed: raise ValueError('unexpected query fields: '+str(sorted(set(d)-allowed)))
            if 'query_id' in d: textvec(d['query_id'],'query_id',self.n)
            for key in ('condition_id','family_id','background_id'):
                if key in d: textvec(d[key],key,self.n)
            for key in QUERY_SOURCE_IDS:
                if key in d:
                    values=d[key]
                    if values.dtype.kind!='U' or values.shape not in ((),(self.n,)):
                        raise ValueError(f'{key}: expected text shared by the archive or one identifier per query')
                    d[key]=np.broadcast_to(values,(self.n,))
        if 'gene_groups' in d:
            a=d['gene_groups'];
            if a.shape!=(self.genes,) or a.dtype.kind not in 'iu' or a.min()<0: raise ValueError('gene_groups')
        self.gene_groups=d.get('gene_groups')
        from .provenance import audit_archive_provenance
        self.provenance_audit=audit_archive_provenance(d)
    def _view(self,k,axes):
        d=self.data; keys={k+'_x',k+'_mask',k+'_names'}
        if not keys&d.keys(): return 0
        if not keys<=d.keys(): raise ValueError('incomplete '+k)
        x,m=d[k+'_x'],d[k+'_mask']
        if x.shape[:-1]!=axes or x.shape!=m.shape or x.dtype.kind!='f' or m.dtype!=np.bool_: raise ValueError(k)
        for i in range(0,self.n,16):
            if not np.isfinite(x[i:i+16][m[i:i+16]]).all(): raise ValueError(k)
        names=textvec(d[k+'_names'],k,x.shape[-1]);
        if len(set(names))!=len(names): raise ValueError('duplicate view feature')
        return x.shape[-1]
    def indices(self,role): return np.flatnonzero(self.splits==role)
    def require_single_step_query(self):
        if any(len(path)>1 for path in self.trajectories):
            raise ValueError('fixed-endpoint inference accepts independent single steps; use rollout for a multi-step schedule')
    def schema(self):
        d=self.data; out={'feature_names':self.features.tolist(),'expression_unit':self.expression_unit,'observation_unit':self.observation_unit,'species':self.species,'context_names':d.get('context_names',np.array([],dtype='U')).tolist(),'paired_names':d.get('paired_names',np.array([],dtype='U')).tolist(),'program_signature':hashlib.sha256(np.asarray(d['program_matrix'],np.float32).tobytes()+str(d['program_source']).encode()+str(d['program_names'].tolist()).encode()).hexdigest() if 'program_matrix' in d else None}
        if self.kind in ('endpoint','query'): out.update(action_names=self.action_names,action_version=self.action_version,source_kind=self.source_kind,endpoint_label=self.endpoint_label,dose_unit=self.dose_unit)
        out['normalization_target_sum']=self.normalization_target_sum
        return out
    def schedule_batch(self,rows,device):
        """Read actions and intervals without accessing any expression or observed source clock."""
        d=self.data
        def tensor(k):
            return torch.as_tensor(np.array(d[k][rows],copy=True),device=device)
        protocol={}
        if 'event' in d: protocol['event']=tensor('event').long()
        if 'elapsed_hours' in d: protocol['elapsed_hours']=tensor('elapsed_hours').float()
        return {'source':protocol,'condition':{
            'features':{k:tensor('action_'+k+'_x').float() for k in self.action_blocks},
            'masks':{k:tensor('action_'+k+'_mask') for k in self.action_blocks},
            'intensity':tensor('intensity').float(),'active':tensor('active')}}

    def batch(self,rows,stats,device,cap=None,rng=None):
        rows=np.asarray(rows); d=self.data; rng=np.random.default_rng(0) if rng is None else rng
        def tensor(a): return torch.as_tensor(np.array(a,copy=True),device=device)
        def cloud(prefix,spatial=False):
            x=d[prefix+'_x'][rows]; v=d[prefix+'_valid'][rows]; o=observed_rows(d,prefix,rows)
            size=x.shape[1] if cap is None else min(x.shape[1],cap)
            cvkey='coord_valid' if prefix=='source' else 'target_coord_valid'
            cv=d.get(cvkey,d[prefix+'_valid'])[rows] if spatial else np.zeros_like(v)
            if (cv.any(1)&(v.sum(1)>size)).any(): raise ValueError('prepare coherent spatial patches before batching; random spatial subsampling forbidden')
            if size<x.shape[1]:
                picks=[]
                for mask in v:
                    ids=np.flatnonzero(mask); n=min(len(ids),size)
                    chosen=ids if len(ids)<=size else np.sort(rng.choice(ids,n,replace=False))
                    picks.append(np.pad(chosen,(0,size-n),constant_values=chosen[0]))
                pick=np.asarray(picks); i=np.arange(len(rows))[:,None]; counts=np.minimum(v.sum(1),size)
                x=x[i,pick]; o=o[i,pick]; v=np.arange(size)[None,:]<counts[:,None]; o=o&v[...,None]
            else: pick=None
            x=tensor(x).float(); o=tensor(o); v=tensor(v)
            return {'x':stats.transform(x,o),'observed':o,'valid':v},pick
        src,pick=cloud('source','coords' in d)
        if 'source_time_hours' in d:
            src['source_time_hours']=tensor(d['source_time_hours'][rows]).float()
        for key in ('coords','coord_valid','paired_x','paired_mask','context_x','context_mask'):
            if key not in d: continue
            x=d[key][rows]
            if pick is not None and key.startswith(('coord','paired')): x=x[np.arange(len(rows))[:,None],pick]
            new={'paired_x':'paired','context_x':'context'}.get(key,key)
            t=tensor(x); src[new]=t if t.dtype==torch.bool else t.float()
            if new=='coord_valid': src[new]=src[new]&src['valid']
            if new=='paired_mask': src[new]=src[new]&src['valid'][...,None]
        if 'coords' in src and 'coord_valid' not in src: src['coord_valid']=src['valid'].clone()
        out={'source':src}
        if self.group_aux_dim:
            src['group_aux']=tensor(d['group_aux_x'][rows]).float()
            src['group_aux_mask']=tensor(d['group_aux_mask'][rows])
        if self.kind=='endpoint':
            out['target'],tpick=cloud('target','target_coords' in d)
            if 'target_coords' in d:
                tc=d['target_coords'][rows]; tv=d.get('target_coord_valid',d['target_valid'])[rows]
                if tpick is not None:
                    tc=tc[np.arange(len(rows))[:,None],tpick]; tv=tv[np.arange(len(rows))[:,None],tpick]
                out['target']['coords']=tensor(tc).float()
                out['target']['coord_valid']=tensor(tv)&out['target']['valid']
        if self.kind in ('endpoint','query'):
            schedule=self.schedule_batch(rows,device)
            src.update(schedule['source'])
            out['condition']=schedule['condition']
        return out

class GeneStats:
    def __init__(self,mean,std,count): self.mean=np.asarray(mean,np.float32); self.std=np.asarray(std,np.float32); self.count=np.asarray(count,np.int64)
    @classmethod
    def fit(cls,archive):
        d=archive.data; idx=archive.indices('train'); g=archive.genes
        sums=np.zeros(g,np.float64); squares=sums.copy(); count=np.zeros(g,np.int64)
        for i in idx:
            m=observed_rows(d,'source',i); x=np.where(m,d['source_x'][i],0).astype(np.float64)
            sums+=x.sum(0); squares+=(x*x).sum(0); count+=m.sum(0)
        mean=sums/np.maximum(count,1); var=squares/np.maximum(count,1)-mean**2
        std=np.sqrt(np.maximum(var,0)); std[std<1e-5]=1.
        return cls(mean,std,count)
    def transform(self,x,mask):
        if (mask & torch.as_tensor(self.count==0,device=x.device)).any(): raise ValueError('query observes gene never fitted in training; revise panel')
        return ((x.masked_fill(~mask,0)-x.new_tensor(self.mean))/x.new_tensor(self.std)).masked_fill(~mask,0)
    def inverse(self,x): return x*x.new_tensor(self.std)+x.new_tensor(self.mean)
    def state(self): return {'mean':self.mean.tolist(),'std':self.std.tolist(),'count':self.count.tolist()}


def audit_transfer(static,endpoint):
    # Strict inductive pretraining: all source populations in held-out endpoints
    # must be absent from pretraining, even if their labels were never used.
    for key in ('feature_names','expression_unit','observation_unit','species','normalization_target_sum','context_names','paired_names','program_signature'):
        if key=='paired_names' and not endpoint.paired_dim:
            continue
        if static.schema()[key]!=endpoint.schema()[key]: raise ValueError('pretraining schema differs: '+key)
    train_ids=set(static.groups[static.splits=='train'])|set(static.groups[static.splits=='val'])
    train_pop=set(static.sources[static.splits=='train'])|set(static.sources[static.splits=='val'])
    if static.group_aux_dim:
        used=(static.splits!='test') & static.data['group_aux_mask'].any(1)
        train_pop.update(static.data['group_aux_source_id'][used])
    held=endpoint.splits!='train'
    if train_ids&set(endpoint.groups[held]) or train_pop&(set(endpoint.sources[held])|set(endpoint.target_ids[held])): raise ValueError('pretraining overlaps endpoint validation/test')
