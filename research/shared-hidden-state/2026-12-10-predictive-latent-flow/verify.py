"""Independently replay fitted latent transitions and check their training moments."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TIMES = np.arange(49, 189, 5)
HOURS = 0.5


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def coordinates(raw):
    # At t, read t-15 through t-1. The state at t+5 first includes the new block.
    features = np.stack([raw[:, t-15:t].reshape(len(raw), 5, 3).mean(axis=2, dtype=float)
                         for t in np.r_[TIMES,189]], axis=1)
    next_blocks = np.stack([raw[:, t:t+5].mean(axis=1, dtype=float) for t in TIMES], axis=1)
    return features, next_blocks


class Audit:
    def __init__(self):
        self.max_abs_error = {}
        self.counts = {}

    def check(self, key, actual, reference, atol=2.e-8):
        a, b = np.array(actual, dtype=float), np.array(reference, dtype=float)
        assert a.shape == b.shape, (key,a.shape,b.shape)
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=atol,equal_nan=True,err_msg=key)
        valid = np.isfinite(b)
        if valid.any():
            self.max_abs_error[key] = max(self.max_abs_error.get(key,0.),float(np.abs(a[valid]-b[valid]).max()))
        self.counts[key] = self.counts.get(key,0) + a.size


def ridge_response(w, name, x):
    return (x-w[name+'_mean'])/w[name+'_scale'] @ w[name+'_coef'] + w[name+'_bias']


def encode(w,name,x):
    return (x-w[name+'_xmean'])/w[name+'_xscale'] @ w[name+'_axes']


def normalized_weights(panel, ids):
    date,plate,well = (panel[k][ids] for k in ('date','plate','well'))
    weights = np.zeros(len(ids))
    for d in np.unique(date):
        plates = np.unique(plate[date==d])
        for p in plates:
            sel = (date==d) & (plate==p)
            wells = np.unique(well[sel])
            for q in wells:
                use = sel & (well==q)
                weights[use] = 1 / (len(np.unique(date))*len(plates)*len(wells)*use.sum())
    return weights


def ridge_moments(batches):
    mass, sx, sy, sxx, sxy = 0.,0.,0.,0.,0.
    for x,y,weight in batches:
        weight = np.broadcast_to(weight,len(x))
        mass += weight.sum()
        wx = weight[:,None]*x
        sx += wx.sum(0)
        sy += weight@y
        sxx += wx.T@x
        sxy += wx.T@y
    mx,my = sx/mass,sy/mass
    return mx,my,sxx/mass-np.outer(mx,mx),sxy/mass-np.outer(mx,my)


def check_ridge(w, key, batches, alpha, audit):
    mx,my,C,D = ridge_moments(batches)
    sd = np.sqrt(np.maximum(0,np.diag(C)))
    sd[sd<1.e-8] = 1
    audit.check('ridge_mean',w[key+'_mean'],mx)
    audit.check('ridge_scale',w[key+'_scale'],sd)
    audit.check('ridge_bias',w[key+'_bias'],my)
    gram = C/np.outer(sd,sd) + alpha*np.eye(len(mx))
    stationarity = gram@w[key+'_coef']-D/sd[:,None]
    audit.check('ridge_normal_equations',stationarity,np.zeros_like(stationarity))


GAUSS = (1 + np.array([-np.sqrt(.6),0.,np.sqrt(.6)]))/2
GAUSS_WEIGHT = np.array([5,8,5])/18


def field(z, dose, enabled, time, cut):
    d = np.broadcast_to(dose,len(z)); a = np.broadcast_to(enabled,len(z))
    clock = (time-29)/160
    return np.column_stack((z,d,a,z*d[:,None],z*a[:,None],np.full(len(z),clock),
                            np.full(len(z),clock**2),a*(time-cut)/40))


def direct_x(z,d):
    d=np.broadcast_to(d,len(z))
    return np.column_stack((z,d,z*d[:,None]))


def audit_fit(p, x, y, ids, fold, w, audit):
    mass=normalized_weights(p,ids)
    train = x[ids]
    n=len(TIMES)-3
    assert TIMES[n-1]==169
    src=train[:,:n].copy()
    targets=np.stack([y[ids,j:j+n] for j in (0,1,3)],axis=2)
    mean=np.average(src.mean(1),weights=mass,axis=0)
    scale=np.sqrt(np.average(((src-mean)**2).mean(1),weights=mass,axis=0))
    scale[scale<1.e-8]=1
    src=(src-mean)/scale
    for day,plate,well in set(zip(p['date'][ids],p['plate'][ids],p['well'][ids])):
        rows=(p['date'][ids]==day)&(p['plate'][ids]==plate)&(p['well'][ids]==well)
        src[rows]-=np.mean(src[rows],axis=0)
        targets[rows]-=np.mean(targets[rows],axis=0)
    C=np.einsum('ntd,nte,n->de',src,src,mass,optimize=True)/n
    D=np.einsum('ntd,nte,n->de',src,targets,mass,optimize=True)/n
    audit.check('within_well_covariance',C,w[fold+'_residual_xx'])
    audit.check('future_cross_covariance',D,w[fold+'_residual_xy'])
    ev,V=np.linalg.eigh(C)
    audit.check('pca_spectrum',ev[::-1],w[fold+'_pca_spectrum'])
    root=(V*np.sqrt(ev+.01))@V.T
    U,S,_=np.linalg.svd(np.linalg.solve(root,D),full_matrices=False)
    audit.check('rrr_spectrum',S,w[fold+'_rrr_spectrum'])
    dose=np.log1p(p['dose'][ids])/np.log(11)
    inhib=p['arm'][ids]=='inhibit'
    obs0=p['y'][ids,44:49].mean(1,dtype=float)
    for base in ('pca','rrr'):
        k=fold+'_'+base
        audit.check('encoder_mean',mean,w[k+'_xmean']);audit.check('encoder_scale',scale,w[k+'_xscale'])
        coeff=w[k+'_axes']
        directions=coeff if base=='pca' else root@coeff
        ref=V[:,-2:] if base=='pca' else U[:,:2]
        audit.check('metric_orthonormality',directions.T@directions,np.eye(2))
        audit.check('basis_projector',directions@directions.T,ref@ref.T)
        z=encode(w,k,train)
        reader_obs=np.column_stack((obs0,y[ids]))
        check_ridge(w,k+'_reader',((z[:,j],reader_obs[:,j:j+1],mass) for j in range(len(TIMES)+1)),.01,audit)
        def batches(is_flow):
            for j,t in enumerate(TIMES):
                prev,after=z[:,j],z[:,j+1]
                delta=after-prev
                arm=inhib*(t>=149)
                if is_flow:
                    for u,wt in zip(GAUSS,GAUSS_WEIGHT):
                        yield field((1-u)*prev+u*after,dose,arm,t+5*u,149),delta/HOURS,mass*wt
                else:
                    yield field(prev,dose,arm,t+2.5,149),delta,mass
        for stage in ('fm','step'):
            check_ridge(w,k+'_'+stage,batches(stage=='fm'),.01,audit)
    for base in ('raw','history','pca','rrr'):
        v=p['y'][ids,34:49] if base=='raw' else train[:,0]
        if base in ('pca','rrr'):v=encode(w,fold+'_'+base,v)
        for bit in (0,1):
            pick=inhib==bool(bit)
            m=normalized_weights(p,ids[pick])
            ds=direct_x(v[pick],dose[pick])
            check_ridge(w,fold+'_direct_'+base+'_g'+str(bit),[(ds,y[ids[pick]],m)],.01,audit)


def integrate(w,key,z,d,flag,times,cut,sub):
    # Evaluate the learned field pointwise on cell coordinates rather than factorizing affine maps.
    path=[]
    bank=key.rsplit('_',1)[0]
    for t in times:
        a=np.asarray(flag)*(t>=cut)
        if key.endswith('_step'):
            z=z+ridge_response(w,key,field(z,d,a,t+2.5,cut))
        else:
            h=HOURS/sub
            for step in range(sub):
                time=t+5*step/sub
                first=ridge_response(w,key,field(z,d,a,time,cut))
                v=ridge_response(w,key,field(z+.5*h*first,d,a,time+2.5/sub,cut))
                z=z+h*v
        path.append(ridge_response(w,bank+'_reader',z)[:,0])
    return np.column_stack(path),z


def audit_panel(p,x,y,mask,cut,path,w,folds,audit):
    rows=np.flatnonzero(mask)
    with np.load(path,allow_pickle=False) as f: out=dict(f)
    for k in ('date','plate','well','arm','dose','source_row'):
        np.testing.assert_array_equal(out[k],p[k][rows])
    np.testing.assert_array_equal(out['cut'],np.full(len(rows),cut))
    np.testing.assert_array_equal(out['original_cut'],p['cut'][rows])
    audit.check('next_five_raw_frames',out['truth'],y[rows])
    audit.check('last_source_five',out['initial_observed'],p['y'][rows,44:49].mean(1,dtype=float))
    split=np.searchsorted(TIMES,cut)
    for fold,record in folds.items():
        idx=np.flatnonzero(out['date']==record['held_date']); ids=rows[idx]
        assert not np.intersect1d(out['source_row'][idx],w[fold+'_train_source_row']).size
        assert len(ids)>0
        dose,=np.unique(out['dose'][idx]); dos=np.log1p(dose)/np.log(11)
        fact=(out['arm'][idx]=='inhibit').astype(float)
        donors=np.full(len(idx),-1)
        grp=np.column_stack((p['plate'][ids],p['well'][ids]))
        for g in np.unique(grp,axis=0):
            members=np.flatnonzero((grp==g).all(1))
            if len(members)>1:
                ordered=members[np.argsort(p['source_row'][ids[members]])]
                donors[ordered]=ordered[np.arange(len(ordered))-1]
        np.testing.assert_array_equal(out['swap_donor_source_row'][idx],np.where(donors<0,-1,p['source_row'][ids[donors]]))
        for base in ('pca','rrr'):
            bank=fold+'_'+base
            z0=encode(w,bank,x[ids,0]); observed=encode(w,bank,x[ids,split])
            audit.check('source_state',z0,out[base+'_start'][idx]);audit.check('observed_mid',observed,out[base+'_observed_mid'][idx])
            for op in ('step','fm'):
                name=base+'_'+op; key=fold+'_'+name
                for sub in ((4,2,8) if op=='fm' else (1,)):
                    prefix,mid=integrate(w,key,z0,dos,0.,TIMES[:split],cut,sub)
                    path_f,_=integrate(w,key,mid,dos,fact,TIMES[split:],cut,sub)
                    primary=(op=='step' or sub==4)
                    label=name if primary else name+'_rk'+str(sub)
                    audit.check(label,np.column_stack((prefix,path_f)),out[label][idx])
                    if not primary:continue
                    audit.check('forecast_mid',mid,out[name+'_mid'][idx])
                    swap=z0+(mid[donors]-z0[donors]);swap[donors<0]=np.nan
                    for how,point,actions in [('swap',swap,fact),('skip',z0,fact),('restart',observed,fact),
                                             ('if_continue',mid,0.),('if_inhibit',mid,1.)]:
                        o=out[name+'_'+how][idx]
                        if how=='if_inhibit' and dose==0:
                            assert np.isnan(o).all();continue
                        np.testing.assert_array_equal(o[:,:split],out[name][idx,:split])
                        suffix,_=integrate(w,key,point,dos,actions,TIMES[split:],cut,sub)
                        audit.check(how,np.column_stack((prefix,suffix)),o)
        for base in ('raw','history','pca','rrr'):
            v=p['y'][ids,34:49] if base=='raw' else x[ids,0]
            if base in ('pca','rrr'):v=encode(w,fold+'_'+base,v)
            inp=direct_x(v,dos); name='direct_'+base
            g0,g1=[ridge_response(w,fold+'_'+name+'_g'+str(i),inp) for i in (0,1)]
            treatment=g0.copy()
            treatment[:,split:]=g0[:,split:]+g1[:,20:20+28-split]-g0[:,20:20+28-split]
            audit.check('direct',np.where(fact[:,None]==1,treatment,g0),out[name][idx])
            audit.check('direct_continue',g0,out[name+'_if_continue'][idx])
            if dose>0:audit.check('direct_inhibit',treatment,out[name+'_if_inhibit'][idx])
            else:assert np.isnan(out[name+'_if_inhibit'][idx]).all()
    return {'rows':len(rows),'sha256':sha(path)}


def main(panel_path, directory):
    with np.load(panel_path,allow_pickle=False) as handle:p=dict(handle)
    with np.load(directory/'weights.npz',allow_pickle=False) as handle:w=dict(handle)
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf8'))
    assert manifest['input_sha256']==sha(panel_path)
    usable=np.isfinite(p['y'][:,34:189]).all(1)
    assert (~usable).sum()==manifest['incomplete_cells_excluded']
    p={k:v[usable] for k,v in p.items()}
    assert np.unique(p['source_row']).size==len(p['y'])
    assert not np.isin(p['well'][p['arm']=='natural'],['10','15']).any()
    audit=Audit()
    audit.check('clock_boundaries',manifest['frame_boundaries'],np.r_[TIMES,189])
    audit.check('basis_boundaries',manifest['basis_source_boundaries'],TIMES[:25])
    audit.check('gauss_times',manifest['gl_nodes'],GAUSS);audit.check('gauss_weights',manifest['gl_weights'],GAUSS_WEIGHT)
    assert manifest['physical_hours_per_edge']==.5 and manifest['rrr_query_offsets']==[1,2,4]
    assert manifest['rank']==2 and manifest['ridge']==.01
    x,y=coordinates(p['y'])
    allowed=np.isin(p['dose'],[0.,1.,10.])&(p['cut']==149)
    folds=manifest['folds']
    assert len(folds)==3 and {r['held_date'] for r in folds.values()}==set(p['date'])
    for key,r in folds.items():
        ids=np.flatnonzero(allowed & (p['date']!=r['held_date']))
        assert sorted(np.unique(p['date'][ids]))==r['training_dates'] and len(ids)==r['rows']
        np.testing.assert_array_equal(w[key+'_train_source_row'],p['source_row'][ids])
        audit_fit(p,x,y,ids,key,w,audit)
    panels={'natural':(p['arm']=='natural',149)}
    for dose in (1.,3.164,10.):
        for cut,name in ((149,'15h'),(179,'18h')):
            mask=(p['dose']==dose)&((p['arm']=='continue')|((p['arm']=='inhibit')&(p['cut']==cut)))
            panels[f'dose{dose:g}_{name}']=mask,cut
    assert set(panels)==set(manifest['groups'])
    checks={}
    for name,(mask,cut) in panels.items():
        checks[name]=audit_panel(p,x,y,mask,cut,directory/name/'predictions.npz',w,folds,audit)
    receipt={'panels':checks,'weights_sha256':sha(directory/'weights.npz'),'panel_sha256':sha(panel_path),
             'folds':folds,'max_abs_error':audit.max_abs_error,'checked_values':audit.counts}
    (directory/'verify.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Verified',sum(audit.counts.values()),'values from',len(checks),'panels')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();main(args.panel,args.out)
