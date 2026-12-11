"""Independent replay of the late-inhibition and origin-memory evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify import case_weights, digest, groups, normal_equations, predict, shape


TIMES = np.arange(49, 189, 5)
ARMS = ('continue', 'inhibit')
METHODS = ('shared', 'anchor', 'direct', 'erase_anchor', 'swap_anchor', 'shared_swap_mid',
           'shared_skip_mid', 'shared_restart', 'anchor_swap_mid', 'anchor_skip_mid', 'anchor_restart')


def panel(path):
    with np.load(path, allow_pickle=False) as p:
        chunks = p['y'][:, 34:189].reshape(len(p['y']), 31, 5)
        b = np.mean(chunks, axis=2, dtype=np.float64)
        use = np.isfinite(b).all(1) & np.isin(p['arm'], ARMS)
        return {k: p[k][use] for k in ('plate','well','arm','source_row')} | {
            'index': np.flatnonzero(use), 'b': b[use],
            'z': np.stack((b[use,2:],b[use,1:-1],b[use,:-2]),axis=2)}


def feature(z, arm, t, cut, anchor=None):
    active = arm * int(t >= cut)
    elapsed_egf = np.full(len(arm), (t - 29)/160.)
    s = shape(z)
    cols = [s, active, s*active[:,None], elapsed_egf, elapsed_egf**2, active*max(0,t-cut)/40.]
    if anchor is not None:
        gap = anchor-z[:,0]
        cols.extend((gap,active*gap))
    return np.column_stack(cols)


def roll(w, key, z, arm, times, cut, anchor=None, erase=False):
    trace = []
    for t in times:
        x = feature(z,arm,t,cut,z[:,0] if erase else anchor)
        nxt = z[:,:1] + predict(w,key,x)
        z = np.column_stack((nxt,z[:,:2]))
        trace.append(nxt)
    return np.column_stack(trace), z


def run(args):
    files = {'dose10_15h':args.train,'dose1_15h':args.transfer,'dose10_17h':args.late10,'dose1_17h':args.late1}
    meta = json.loads((args.out/'summary.json').read_text(encoding='utf8'))
    assert meta['frames'] == dict(event=29,start=49,train_cut=149,late_cut=169,inclusive_end=188,
                                  step=5,fixed_age_denominator=160,fixed_drug_age_denominator=40)
    assert meta['ridge'] == .01
    with np.load(args.out/'weights.npz', allow_pickle=False) as data:
        w = dict(data)
    fits = meta['weight_folds']
    assert set(fits.values()) == {'1','2','3'} and len(fits) == 3
    assert set(w) == {f'{k}_{name}_{field}' for k in fits for name in ('anchor','shared','g0','g1')
                      for field in ('mean','scale','coef','bias')}
    counts, largest = {}, {}

    def check(label, x, y):
        x,y = np.array(x,dtype=float),np.array(y,dtype=float)
        assert x.shape == y.shape, (label,x.shape,y.shape)
        np.testing.assert_allclose(x,y,atol=2e-8,rtol=2e-9,equal_nan=True,err_msg=label)
        good = np.isfinite(x)
        if good.any(): largest[label] = max(largest.get(label,0.),float(np.abs(x[good]-y[good]).max()))
        counts[label] = counts.get(label,0)+x.size

    source = panel(args.train)
    a = (source['arm'] == 'inhibit').astype(float)
    for k, day in fits.items():
        ix = np.flatnonzero(source['plate'] != day)
        wt = case_weights(source['plate'][ix],source['plate'][ix],source['well'][ix])
        history = source['z'][ix,0]
        for name in ('anchor','shared'):
            origin = history[:,0] if name == 'anchor' else None
            x = np.vstack([feature(source['z'][ix,j],a[ix],t,149,origin) for j,t in enumerate(TIMES)])
            y = np.diff(source['z'][ix,:,0],axis=1).T.reshape(-1,1)
            normal_equations(w,k+'_'+name,x,y,np.tile(wt,len(TIMES)),.01,check)
        for bit in (0,1):
            rows = ix[a[ix]==bit]
            wt_arm = case_weights(source['plate'][rows],source['plate'][rows],source['well'][rows])
            x = source['z'][rows,0]
            normal_equations(w,k+'_g'+str(bit),shape(x),source['b'][rows,3:]-x[:,:1],wt_arm,.01,check)

    reuse, outputs, receipts = {}, {}, {}
    for label,path in files.items():
        dest = args.out/label
        assert not (dest/'weights.npz').exists()
        data = panel(path)
        cut = 149 if label.endswith('15h') else 169
        split = np.searchsorted(TIMES,cut)
        assert TIMES[split] == cut
        summary = json.loads((dest/'summary.json').read_text(encoding='utf8'))
        with np.load(dest/'predictions.npz',allow_pickle=False) as handle:
            p = dict(handle)
        day,well,arm = [p[k].astype(str) for k in ('date','well','arm')]
        raw_ids = np.concatenate([np.where(data['plate'] == d)[0] for d in sorted(fits.values())])
        for col,key in [('source_index','index'),('source_row','source_row'),('plate','plate'),('date','plate'),('well','well'),('arm','arm')]:
            np.testing.assert_array_equal(p[col],data[key][raw_ids])
        assert np.unique(p['source_row']).size == len(raw_ids) == summary['exact_prefix_invariance_cells']
        z = data['z'][raw_ids]
        b = data['b'][raw_ids]
        check('start',p['start_state'],z[:,0]); check('observed_mid',p['observed_mid'],z[:,split]);
        check('truth',p['truth'],b[:,3+split:]); check('truth_prefix',p['truth_prefix'],b[:,3:3+split])
        for tag,d in fits.items():
            ii = np.flatnonzero(day == d)
            x, y = z[ii,0], z[ii,split]
            on = (arm[ii]=='inhibit').astype(float)
            zero,one = np.zeros(len(ii)),np.ones(len(ii))
            donor = np.full(len(ii),-1)
            for _,q in groups(well[ii]):
                assert len(set(arm[ii[q]])) == 1
                if len(q)>1: donor[q] = q[np.arange(len(q))-1]
            np.testing.assert_array_equal(p['donor_source_index'][ii], np.where(donor<0,-1,p['source_index'][ii[donor]]))
            for name in ('anchor','shared'):
                key = tag+'_'+name
                orig = x[:,0] if name == 'anchor' else None
                prefix,m = roll(w,key,x,zero,TIMES[:split],cut,orig)
                alt,m2 = roll(w,key,x,one,TIMES[:split],cut,orig)
                np.testing.assert_array_equal(prefix,alt); np.testing.assert_array_equal(m,m2)
                check('prefix',p[name+'_prefix'][ii],prefix); check('pred_mid',p[name+'_mid'][ii],m)
                wrong = x+(m[donor]-x[donor]); wrong[donor<0] = np.nan
                for suffix,state in [('_swap_mid',wrong),('_restart',y),('_skip_mid',x),('',m)]:
                    curve,_ = roll(w,key,state,on,TIMES[split:],cut,orig)
                    check(name+suffix,p[name+suffix][ii],curve)
                for schedule,flag in zip(ARMS,(zero,one)):
                    curve,_ = roll(w,key,m,flag,TIMES[split:],cut,orig)
                    check('counterfactual',p[name+'_if_'+schedule][ii],curve)
                if name == 'anchor':
                    for control,origin,erase in [('swap_anchor',np.where(donor<0,np.nan,orig[donor]),False),
                                                 ('erase_anchor',orig,True)]:
                        curve,_ = roll(w,key,x,on,TIMES,cut,origin,erase)
                        check(control,p[control][ii],curve[:,split:])
            g0,g1 = [x[:,:1]+predict(w,tag+'_g'+str(bit),shape(x)) for bit in (0,1)]
            n = len(TIMES)-split
            c,i = g0[:,split:],g0[:,split:]+(g1[:,20:20+n]-g0[:,20:20+n])
            if cut == 149: check('collapse_at_training_cut',i,g1[:,20:])
            check('continue_direct',c,p['direct_if_continue'][ii]); check('inhibit_direct',i,p['direct_if_inhibit'][ii])
            check('direct',np.where(on[:,None]==1,i,c),p['direct'][ii])
        moments = {(s['date'],s['well'],s['arm']):s for s in summary['cut_within_well']}
        macro = {}
        for (d,a0), selection in groups(day,arm):
            by_well = list(groups(well[selection]))
            vals = summary['by_arm_date'][a0][d]
            def avg(curve): return np.mean([np.mean(curve[selection[q]],axis=0) for _,q in by_well],axis=0)
            check('day_truth',avg(p['truth']),vals['truth_mean'])
            for name in METHODS:
                error = avg((p[name]-p['truth'])**2)
                if not np.isfinite(error).all():
                    assert name not in vals['methods']; continue
                saved = vals['methods'][name]
                check('day_arm_curve',error,saved['trajectory_mse']); check('day_arm_prediction',avg(p[name]),saved['prediction_mean'])
                check('day_arm_score',[error.mean(),error[-1]],[saved['mse'],saved['final_mse']])
                macro.setdefault((a0,name),[]).append(error.mean())
            for (wid,),q in by_well:
                idx = selection[q]
                cell = moments[(d,wid,a0)]
                assert cell['cells'] == len(idx)
                for name in ('shared','anchor'):
                    for field,sub in [('level',0),('change',p['start_state'][idx,0])]:
                        u,v = p[name+'_mid'][idx,0]-sub,p['observed_mid'][idx,0]-sub
                        vx,vy=np.var(u),np.var(v)
                        correlation = np.corrcoef(u,v)[0,1] if min(vx,vy)>0 else np.nan
                        s=cell[name][field]
                        check('dispersion',[vx,vy,vx/vy if vy>0 else np.nan,correlation],
                              [s[k] for k in ('predicted_variance','observed_variance','ratio','correlation')])
        for (a0,name), vals in macro.items():
            if len(vals)==len(fits): check('day_balanced_macro',np.mean(vals),summary['arm_macro_mse'][a0][name])
        for name in ('shared','anchor'):
            sc = summary['branch_contrast'][name]
            rmses = {'open':[],'direct':[]}
            for d in fits.values():
                saved = sc['by_date'][d]
                def armavg(a0,v):
                    ii=np.flatnonzero((day==d)&(arm==a0))
                    return np.mean([v[ii[q]].mean(0) for _,q in groups(well[ii])],axis=0)
                diff = armavg('inhibit',p['truth'])-armavg('continue',p['truth'])
                check('factual_difference',diff,saved['observed_difference'])
                for m,tag in [('open',name),('direct','direct')]:
                    v = p[tag+'_if_inhibit']-p[tag+'_if_continue']
                    forecast=(armavg('inhibit',v)+armavg('continue',v))/2
                    val=float(np.sqrt(np.mean((diff-forecast)**2)))
                    check('branch_difference',forecast,saved[m]['predicted_difference']);check('branch_rmse',val,saved[m]['rmse'])
                    rmses[m].append(val)
            for m,v in rmses.items():check('branch_macro',np.mean(v),sc['mean_date_rmse'][m])
        reuse[label]={a0:set(p['source_row'][arm==a0]) for a0 in ARMS}
        c=arm=='continue'; idx=np.argsort(p['source_row'][c]); outputs[label]={name:p[name][c][idx] for name in ('source_row','truth','shared','anchor','direct')}
        receipts[label] = dict(cells=len(raw_ids),wells=len(moments),input_sha256=digest(path),predictions_sha256=digest(dest/'predictions.npz'))
    for dose in ('dose1','dose10'):
        e,l=dose+'_15h',dose+'_17h'
        assert reuse[e]['continue'] == reuse[l]['continue'] and reuse[e]['inhibit'].isdisjoint(reuse[l]['inhibit'])
        for a0 in ARMS: assert len(reuse[e][a0]&reuse[l][a0])==meta['early_late_overlap'][dose][a0]
        np.testing.assert_array_equal(outputs[e]['source_row'],outputs[l]['source_row'])
        for name in ('truth','shared','anchor','direct'):check('reused_continue_alignment',outputs[e][name][:,-4:],outputs[l][name])
    low=set.union(*(v[a] for k,v in reuse.items() if k.startswith('dose1_') for a in ARMS))
    high=set.union(*(v[a] for k,v in reuse.items() if k.startswith('dose10_') for a in ARMS))
    assert low.isdisjoint(high)
    receipt={'panels':receipts,'weights_sha256':digest(args.out/'weights.npz'),'early_late_overlap':meta['early_late_overlap'],
             'max_abs_error':largest,'checked_values':counts,'folds':fits}
    (args.out/'verification.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n', encoding='utf8')
    print('Validated',sum(counts.values()),'numeric entries on',len(files),'panels')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('train','transfer','late10','late1','out'):p.add_argument('--'+flag,type=Path,required=True)
    run(p.parse_args())
