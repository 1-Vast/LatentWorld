"""Audit training innovations, one-observation updates, Gaussian scores and new-well identity."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.special import ndtr, ndtri

from verify import Audit, TIMES, coordinates, direct_x, encode, integrate, normalized_weights, ridge_response, sha
from verify_shrink import aliases, load


ARM_NAMES = ('continue','inhibit')
Q_NAMES = ('natural','EGF','inhibit')


def empirical_noise(panel,ids,fold,frozen):
    raw=panel['y'][ids]
    x,next_y=coordinates(raw)
    truth=np.column_stack((raw[:,44:49].mean(1), next_y))
    z=encode(frozen,fold+'_rrr',x)
    r=truth-ridge_response(frozen,fold+'_reader',z).squeeze(-1)
    w=normalized_weights(panel,ids)
    r_mean=w@r.mean(1)
    noise={'R':float(w@np.mean((r-r_mean)**2,axis=1))}
    arm=panel['arm'][ids]; dose=np.log1p(panel['dose'][ids])/np.log(11)
    groups=np.where(arm[:,None]=='natural',0,np.where((arm[:,None]=='inhibit')&(TIMES>=149),2,1))
    for name in ('fm05','teacher'):
        model,key=aliases(frozen,fold,name)
        err=np.empty((len(ids),len(TIMES),2))
        for j,t in enumerate(TIMES):
            _,forecast=integrate(model,key,z[:,j],dose,arm=='inhibit',[t],149,4 if name=='fm05' else 1)
            err[:,j]=z[:,j+1]-forecast
        covariances,means=[],[]
        for kind in range(3):
            selected=groups==kind
            valid=selected.any(1)
            local=normalized_weights(panel,ids[valid])
            weights=local[:,None]*selected[valid]/selected[valid].sum(1)[:,None]
            residual=err[valid]
            mean=np.einsum('ij,ijd->d',weights,residual)
            centered=residual-mean
            means.append(mean)
            covariances.append(np.einsum('ij,ijd,ije->de',weights,centered,centered,optimize=True))
        noise[name]=np.stack(covariances)
        noise[name+'_mean']=np.stack(means)
    return noise


def gaussian_crps(y,mean,sd):
    # E|X-y| - E|X-X'|/2, with the second term sigma/sqrt(pi).
    safe=np.where(sd>0,sd,1.)
    standardized=(y-mean)/safe
    abs_error=(y-mean)*(2*ndtr(standardized)-1)+safe*np.sqrt(2/np.pi)*np.exp(-standardized**2/2)
    return np.where(sd>0,abs_error-sd/np.sqrt(np.pi),np.abs(y-mean))


def single_edge(weights,fold,method,dose,active,t,cut,z):
    model,key=aliases(weights,fold,method)
    _,next_z=integrate(model,key,z,dose,active,[t],cut,4 if method=='fm05' else 1)
    return next_z


def observed_forecast(frozen,fold,name,z,scalar,dose,cut,action,noise,noacc,updated):
    # Compute the Jacobian by finite differences about zero, separately at each clock.
    reader=fold+'_reader'
    h=(frozen[reader+'_coef'][:,0]/frozen[reader+'_scale']).reshape(2,1)
    read=lambda m: ridge_response(frozen,reader,m)[:,0]
    q=noise[name]
    R=noise['R']
    P=np.zeros((2,2))
    curves,scales=[],[]
    for t in TIMES:
        if t==cut and updated:
            gain=(P@h)/(float((h.T@P@h).item())+R)
            z=z+(scalar-read(z))[:,None]*gain[:,0]
            L=np.eye(2)-gain@h.T
            P=L@P@L.T+R*(gain@gain.T)
        active=float(t>=cut and bool(action))
        kind=2 if active else (1 if dose else 0)
        logdose=np.log1p(dose)/np.log(11)
        points=np.stack((np.zeros(2),np.array([.5,0]),np.array([0,.5])))
        dest=single_edge(frozen,fold,name,logdose,active,t,cut,points)
        A=2*(dest[1:]-dest[:1])
        z=single_edge(frozen,fold,name,logdose,active,t,cut,z)
        P=q[kind].copy() if noacc else A.T@P@A+q[kind]
        assert np.linalg.eigvalsh(P).min()>-1.e-10
        curves.append(read(z))
        scales.append(np.sqrt(float((h.T@P@h).item())+R))
    return np.stack(curves,axis=1),np.tile(scales,(len(z),1))


def valid_panel(path):
    p=load(path)
    good=np.isfinite(p['y'][:,34:189]).all(1)
    return {k:v[good] for k,v in p.items()}


def split_audit(main,seen,new):
    existing_wells=set(zip(main['date'],main['plate'],main['well']))|set(zip(seen['date'],seen['plate'],seen['well']))
    new_wells=set(zip(new['date'],new['plate'],new['well']))
    assert new_wells.isdisjoint(existing_wells)
    assert set(new['source_row']).isdisjoint(set(main['source_row'])|set(seen['source_row']))
    assert np.unique(new['source_row']).size==len(new['source_row'])
    assert set(new['date'])==set(main['date'])==set(seen['date'])
    for p,d,c in [(new,.1,169),(seen,.3164,179)]:
        assert np.all(p['dose']==d) and set(p['arm'])==set(ARM_NAMES)
        assert set(zip(p['date'],p['arm']))=={(day,a) for day in set(p['date']) for a in ARM_NAMES}
        np.testing.assert_array_equal(p['cut'],np.where(p['arm']=='inhibit',c,149))
    return len(new_wells)


def direct_arrays(panel,ids,fold,frozen,cut):
    x=direct_x(panel['y'][ids,34:49],np.log1p(panel['dose'][ids])/np.log(11))
    g0,g1=[ridge_response(frozen,f'{fold}_direct_raw_g{a}',x) for a in (0,1)]
    _,y=coordinates(panel['y'][ids])
    m=(cut-49)//5
    n=28-m
    true_cont=panel['arm'][ids]=='continue'; true_drug=panel['arm'][ids]=='inhibit'
    cont_w=normalized_weights(panel,ids[true_cont]);drug_w=normalized_weights(panel,ids[true_drug])
    cont=y[true_cont]-g0[true_cont]
    drug=y[true_drug,20:]-g1[true_drug,20:]
    def variance(v,w):
        return np.average((v-np.average(v,axis=0,weights=w))**2,axis=0,weights=w)
    def slope(data,prior,w):
        u=prior-np.average(prior,weights=w)
        return np.average((data-np.average(data,axis=0,weights=w))*u[:,None],weights=w,axis=0)/variance(prior,w)
    uc=cont[:,m-1]; ui=y[true_drug,19]-g0[true_drug,19]
    bc=slope(cont[:,m:],uc,cont_w)
    bi=bc+slope(drug[:,:n],ui,drug_w)-slope(cont[:,20:20+n],cont[:,19],cont_w)
    vc=variance(cont,cont_w)
    return dict(beta0=bc,beta1=bi,v0=vc,v1=np.r_[vc[:m],variance(drug[:,:n],drug_w)],
                updated_v0=np.r_[vc[:m],variance(cont[:,m:]-uc[:,None]*bc,cont_w)],
                updated_v1=np.r_[vc[:m],variance(drug[:,:n]-ui[:,None]*bi,drug_w)])


def check_forecasts(panel,out,fold,day,frozen,noise,raw_direct,cut,dose,audit):
    k=(cut-49)//5
    by_row={int(r):j for j,r in enumerate(panel['source_row'])}
    ids=np.array([by_row[int(r)] for r in out['source_row']])
    assert len(ids)==len(np.unique(ids))==len(panel['y'])
    for name in ('date','plate','well','arm','dose'):
        np.testing.assert_array_equal(panel[name][ids],out[name])
    np.testing.assert_array_equal(out['original_cut'],panel['cut'][ids])
    loc=np.flatnonzero(out['date']==day)
    truth=panel['y'][ids[loc],49:189].reshape(len(loc),28,5).mean(2)
    audit.check('factual_future',out['truth'][loc],truth)
    audit.check('only_cut_reading',out['cut_observation'][loc],truth[:,k-1])
    # Rebuild both hypothetical paths for first/middle/last source rows from every physical well.
    pick=[]
    for well in np.unique(out['well'][loc]):
        u=loc[out['well'][loc]==well]; u=u[np.argsort(out['source_row'][u])]
        pick.extend(u[np.unique([0,len(u)//2,len(u)-1])].tolist())
    pick=np.asarray(sorted(pick))
    raw=panel['y'][ids[pick]]
    z0=encode(frozen,fold+'_rrr',raw[:,34:49].reshape(len(raw),5,3).mean(2))
    scalar=raw[:,cut-5:cut].mean(1)
    factual=out['arm'][pick]=='inhibit'
    X=direct_x(raw[:,34:49],np.full(len(raw),np.log1p(dose)/np.log(11)))
    g0,g1=[ridge_response(frozen,f'{fold}_direct_raw_g{a}',X) for a in (0,1)]
    for bit,arm in enumerate(ARM_NAMES):
        for name in ('fm05','teacher'):
            for noacc in (False,True):
                for updated in (False,True):
                    tag=name+('_noacc' if noacc else '')+('_update' if updated else '')
                    mu,sd=observed_forecast(frozen,fold,name,z0,scalar,dose,cut,bit,noise,noacc,updated)
                    for suffix,values in [('',mu),('_sd',sd)]:
                        audit.check('two_suffix'+suffix,out[tag+'_if_'+arm+suffix][pick],values)
                        choose=factual==bool(bit)
                        audit.check('factual'+suffix,out[tag+suffix][pick[choose]],values[choose])
        for updated in (False,True):
            tag='direct_raw'+('_update' if updated else '')
            mu=g0.copy()
            if bit:mu[:,k:]+=g1[:,20:20+28-k]-g0[:,20:20+28-k]
            if updated:mu[:,k:]+=(scalar-g0[:,k-1])[:,None]*raw_direct['beta'+str(bit)]
            sd=np.sqrt(raw_direct[('updated_' if updated else '')+'v'+str(bit)])
            audit.check('direct_scalar_mu',out[tag+'_if_'+arm][pick],mu)
            audit.check('direct_scalar_sd',out[tag+'_if_'+arm+'_sd'][pick],np.broadcast_to(sd,mu.shape))
    for tag in ('fm05','fm05_noacc','teacher','teacher_noacc','direct_raw'):
        for tail in ('','_sd'):
            np.testing.assert_array_equal(out[tag+'_update'+tail][loc,:k],out[tag+tail][loc,:k])
    for tag in ('fm05','teacher'):
        np.testing.assert_array_equal(out[tag][loc],out[tag+'_noacc'][loc])
    return len(pick)


def check_scores(out,stats,k,audit):
    target=out['truth'][:,k:]
    margin=NormalDist().inv_cdf(.9)
    quant=ndtri((np.arange(64)+.5)/64.)
    boundaries=ndtri(np.arange(65)/64.)
    phi=lambda v:np.exp(-v*v/2)/np.sqrt(2*np.pi)
    quantization_l1=(2*phi(quant)-phi(boundaries[:-1])-phi(boundaries[1:])).sum()
    for record in stats['wells']:
        tag=record['method']; day=record['date']; arm=record['arm']
        i=(out['date']==day)&(out['plate']==record['plate'])&(out['well']==record['well'])&(out['arm']==arm)
        assert int(i.sum())==record['cells']
        y=target[i];mu=out[tag][i,k:];sd=out[tag+'_sd'][i,k:]
        assert np.isfinite(sd).all() and (sd>=0).all()
        lo,hi=mu-margin*sd,mu+margin*sd
        # Empirical one-dimensional W1 with equally weighted quantile quadrature per cell.
        approx=[]
        for j in range(y.shape[1]):
            quantiles=(mu[:,j,None]+sd[:,j,None]*quant).flatten()
            approx.append(np.abs(np.sort(quantiles)-np.sort(y[:,j]).repeat(64)).mean())
        vals=[np.mean((mu-y)**2),gaussian_crps(y,mu,sd).mean(),((y>=lo)&(y<=hi)).mean(),
              np.mean(hi-lo),np.mean(approx),np.abs(np.sort(mu,axis=0)-np.sort(y,axis=0)).mean(),
              quantization_l1*sd.mean()]
        audit.check('well_probabilistic_scores',record['values'],vals)
    for arm,days in stats['by_arm_date'].items():
        for day,methods in days.items():
            for tag,res in methods.items():
                vals=[r['values'] for r in stats['wells'] if (r['date'],r['arm'],r['method'])==(day,arm,tag)]
                audit.check('well_balanced_date',res,np.mean(vals,axis=0))
        for tag,vec in stats['macro'][arm].items():
            audit.check('date_balanced_arm',vec,np.mean([m[tag] for m in days.values()],axis=0))


def main(args):
    manifest=json.loads((args.out/'manifest.json').read_text(encoding='utf8'))
    parent=json.loads((args.shrink/'manifest.json').read_text(encoding='utf8'))
    metrics=json.loads((args.out/'metrics.json').read_text(encoding='utf8'))['panels']
    mainp,seen,new=[valid_panel(p) for p in (args.panel,args.seen,args.new)]
    n_wells=split_audit(mainp,seen,new)
    frozen=load(args.shrink/'weights.npz'); saved=load(args.out/'weights.npz')
    assert sha(args.panel)==parent['input_sha256'] and sha(args.seen)==parent['extra_sha256']
    assert sha(args.new)==manifest['new_sha256'] and sha(args.shrink/'weights.npz')==manifest['source_weights_sha256']
    assert manifest['initial_covariance']==0 and manifest['mixture_quantiles']==64
    audit=Audit(); sources={}; cases={}
    for fold,day in manifest['folds'].items():
        assert parent['folds'][fold]['held_date']==day
        tr=np.flatnonzero((mainp['date']!=day)&(mainp['cut']==149)&np.isin(mainp['dose'],[0.,1.,10.]))
        for weights in [frozen,saved]:np.testing.assert_array_equal(weights[fold+'_train_source_row'],mainp['source_row'][tr])
        noise=empirical_noise(mainp,tr,fold,frozen)
        audit.check('R_train_readout',noise['R'],saved[fold+'_R'])
        for name in ('fm05','teacher'):
            audit.check('Q_train_edge',noise[name],saved[fold+'_'+name+'_Q'])
            audit.check('innovation_mean',noise[name+'_mean'],saved[fold+'_'+name+'_innovation_mean'])
        direct={cut:direct_arrays(mainp,tr,fold,frozen,cut) for cut in (149,169,179)}
        for cut,model in direct.items():
            for n,v in model.items():audit.check('direct_training_calibration',v,saved[f'{fold}_direct{cut}_{n}'])
        sources[fold]=day,noise,direct
    for label,p,dose,cut in [('dose0.3164_18h',seen,.3164,179),('dose0.1_17h',new,.1,169)]:
        path=args.out/label/'predictions.npz'; out=load(path)
        assert np.all(out['cut']==cut)
        n=0
        for fold,(day,noise,direct) in sources.items():
            n+=check_forecasts(p,out,fold,day,frozen,noise,direct[cut],cut,dose,audit)
        check_scores(out,metrics[label],(cut-49)//5,audit)
        if dose==.3164:
            previous=load(args.shrink/label/'predictions.npz')
            np.testing.assert_array_equal(out['source_row'],previous['source_row'])
            for name in ('fm05','teacher','direct_raw'):
                for s in ('','_if_continue','_if_inhibit'):
                    audit.check('frozen_mean',out[name+s],previous[name+s])
        cases[label]=dict(sampled_cells=n,all_scored_cells=len(p['y']),sha256=sha(path))
    receipt=dict(panels=cases,independent_dates=sorted(manifest['folds'].values()),new_physical_wells=n_wells,
                 checked_values=audit.counts,max_abs_error=audit.max_abs_error,weights_sha256=sha(args.out/'weights.npz'))
    (args.out/'belief_verify.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Validated',sum(audit.counts.values()),'scalar comparisons')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('panel','shrink','seen','new','out'): parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
