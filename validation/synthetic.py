"""Purely abstract numerical benchmark; no actual compounds or biological effects."""
from pathlib import Path
import numpy as np

def make(out,seed=7):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(seed)
    g=24; n=18; k=5; c=2; w=rng.normal(size=(k,g)).astype('f')*.35; bias=np.full(g,3.,dtype='f'); context_w=rng.normal(size=(c,k))*.35
    def observe(z): return (bias+z@w+rng.normal(scale=.12,size=(len(z),g))).astype('f')
    def cloud(context,shift=None,count=n):
        z=rng.normal(size=(count,k))*.6+context@context_w
        if shift is not None: z=z+shift
        return observe(z)
    def common(x,groups,split,context):
        b=len(x); x=np.asarray(x,'f');
        return dict(source_x=x,source_valid=np.ones(x.shape[:2],bool),source_observed=np.ones((b,g),bool),feature_names=np.array([f'g{i:02}' for i in range(g)]),expression_unit=np.array('log1p_normalized'),group_id=np.asarray(groups),source_id=np.array([f'{key}:source' for key in groups]),split=np.array(split),context_x=np.asarray(context,'f'),context_mask=np.ones((b,c),bool),context_names=np.array(['context_0','context_1']))
    x=[]; groups=[]; split=[]; ctx=[]; coords=[]
    for i in range(60):
        context=rng.normal(size=c); p=rng.uniform(-1,1,(n,2)); z=rng.normal(size=(n,k))*.4+context@context_w; z[:,0]+=p[:,0]; z[:,1]+=p[:,1]
        x.append(observe(z)); groups.append(f'static:{i}'); split.append('train' if i<44 else 'val' if i<52 else 'test'); ctx.append(context); coords.append(p)
    static=common(x,groups,split,ctx); static['coords']=np.asarray(coords,'f')
    static.update(observation_unit=np.array('cell'),species=np.array('abstract'),coordinate_unit=np.array('abstract'))
    for i in range(0,len(x),4): static['source_observed'][i,::3]=False; static['source_x'][i,:,::3]=np.nan
    np.savez_compressed(out/'static.npz',**static)
    descriptors=rng.normal(size=(12,4)).astype('f'); effect=rng.normal(size=(4,k))*.22
    src=[]; tar=[]; groups=[]; split=[]; ctx=[]; fs=[]; ids=[]; family=[]; bg=[]; intens=[]
    for j,d in enumerate(descriptors):
        for h in range(3):
            context=np.array([h-1.,(-1.)**h]);
            for repeat in range(2):
                label='train' if j<8 else 'val' if j<10 else 'test'; strength=float(0.5+repeat*.4); shift=strength*(d@effect)*(1+.25*context[0]);
                src.append(cloud(context)); tar.append(cloud(context,shift,n+4)); groups.append(f'endpoint:{j}:{h}:{repeat}'); split.append(label); ctx.append(context); fs.append(d); ids.append(f'abstract_{j}'); family.append(f'family_{j}'); bg.append(f'bg{h}'); intens.append(strength)
    endpoint=common(src,groups,split,ctx); y=np.asarray(tar,'f'); b=len(y)
    endpoint.update(target_x=y,target_valid=np.ones(y.shape[:2],bool),target_observed=np.ones((b,g),bool),target_id=np.array([f'{key}:target' for key in groups]),condition_id=np.asarray(ids),family_id=np.asarray(family),background_id=np.asarray(bg),protocol=np.array('cold_condition'),source_kind=np.array('contemporaneous_control'),endpoint_label=np.array('abstract_endpoint'),action_version=np.array('synthetic-v1'),active=np.ones(b,bool),intensity=np.asarray(intens,'f'),action_structure_x=np.asarray(fs,'f'),action_structure_mask=np.ones((b,4),bool),action_structure_names=np.array([f'desc{i}' for i in range(4)]))
    endpoint.update(observation_unit=np.array('cell'),species=np.array('abstract'),dose_unit=np.array('abstract'))
    np.savez_compressed(out/'endpoint.npz',**endpoint)
    ix=np.flatnonzero(endpoint['split']=='test')[:2]; keep={'source_x','source_valid','source_observed','context_x','context_mask','active','intensity','action_structure_x','action_structure_mask'}; meta={'feature_names','expression_unit','context_names','source_kind','endpoint_label','action_version','action_structure_names'}
    meta|={'observation_unit','species','dose_unit'}
    query={key:(endpoint[key][ix] if key in keep else endpoint[key]) for key in keep|meta}; query['query_id']=np.array(['query-0','query-1'])
    for key in ('condition_id','family_id','background_id'): query[key]=endpoint[key][ix]
    np.savez_compressed(out/'query.npz',**query)
    return out
