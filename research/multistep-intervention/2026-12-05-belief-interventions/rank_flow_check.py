"""Verify the physical-time velocity and rescore archived, held-out RNA outcomes."""
from pathlib import Path
import hashlib
import json
import numpy as np
from flow import DATA, R, load_data, predict, features, weights


def conditional_position(uniform, q0, q1, d0, d1, elapsed, duration):
    """Return PC position and its physical velocity along a fixed mode's material path."""
    tau=elapsed/duration
    q=(1-tau)*q0+tau*q1
    d=(1-tau)*d0+tau*d1
    rank=2*uniform/(1+d+np.sqrt((1+d)**2-4*d*uniform))
    interval=np.searchsorted(R,rank,side='right').clip(1,len(R)-1)-1
    slope=np.diff(q)[interval]/np.diff(R)[interval]
    velocity=(np.interp(rank,R,q1-q0)
              -slope*(d1-d0)*rank*(1-rank)/(1+d*(1-2*rank)))/duration
    return np.interp(rank,R,q),velocity


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as file:
        for block in iter(lambda:file.read(2**20),b''): h.update(block)
    return h.hexdigest()


def run():
    scores=json.loads(Path('flow-results.json').read_text())
    out={'input_sha256':digest(DATA),'cohorts':{}}
    with np.load(DATA) as archive:
        data={k:archive[k] for k in ['source_x','target_x','source_observed','target_observed',
              'source_valid','target_valid','trajectory_id','step_index','group_id','source_time_hours',
              'elapsed_hours','background_id','split','source_id','target_id']}
    for cohort,entry in scores.items():
        alpha=entry['alphas']['flow']
        with np.load(f'{cohort}-{alpha}-fit.npz') as f:
            d,w=f['modes'],f['weights']
            model=[f[f'flow_{k}'] for k in range(4)]
        rows,cuts,_=load_data(data,cohort)
        rs=[r for r in rows if r['split']=='test']
        flux_error=derivative_error=forward_error=smooth_error=0.
        smallest_density=1.
        with np.load(cohort+'-pred.npz') as pred:
            assert np.array_equal([r['name'] for r in rs],pred['ids'])
            for name in ['direct','flow']:
                j=pred[name+'_joint']
                g=weights(pred['groups'])
                # Cross-entropy of the empirical two-time table, minus the first margin.
                emp=pred['truth'][:,1,:,None]*pred['truth'][:,2,None,:]
                joint_loss=(-emp*np.log(j)).sum((1,2))
                mid=(-pred['truth'][:,1]*np.log(j.sum(2))).sum(1)
                end=(-pred['truth'][:,2]*np.log(j.sum(1))).sum(1)
                forward_error=max(forward_error,abs(float(g@(joint_loss-mid))-entry['metrics'][name]['future_given_mid']))
                smooth_error=max(smooth_error,abs(float(g@(joint_loss-end))-entry['metrics'][name]['mid_given_future']))
        for r in rs:
            q0=r['q'][0]; d0=np.zeros(len(w))
            for k,h in enumerate(np.diff(r['t'])):
                q1=np.sort(q0+h*predict(model,features(q0,r['t'][k],h)))
                d1=d[:,k]
                for frac in [.17,.53,.83]:
                    tau=(1-frac)*d0+frac*d1
                    ranks=(R[:-1]+R[1:])/2
                    # Evaluate all component velocities at the *same* position.
                    latent=ranks+tau[:,None]*ranks*(1-ranks)
                    density=1+tau[:,None]*(1-2*ranks)
                    smallest_density=min(smallest_density,float(density.min()))
                    avg=np.zeros(len(ranks))
                    for u in range(len(w)):
                        args=(latent[u],q0,q1,d0[u],d1[u])
                        xx,v=conditional_position(*args,h*frac,h)
                        eps=h*1e-6
                        lo,_=conditional_position(*args,h*frac-eps,h)
                        hi,_=conditional_position(*args,h*frac+eps,h)
                        derivative_error=max(derivative_error,float(np.abs(v-(hi-lo)/(2*eps)).max()))
                        avg+=w[u]*density[u]*v
                    flux_error=max(flux_error,float(np.abs(avg-np.interp(ranks,R,q1-q0)/h).max()))
                q0,d0=q1,d1
        assert max(forward_error,smooth_error,flux_error)<1e-10 and derivative_error<1e-5 and smallest_density>0
        out['cohorts'][cohort]=dict(physical_velocity_abs_error=derivative_error,
          local_mixture_velocity_abs_error=flux_error,min_checked_mode_density_ratio=smallest_density,
          forward_NLL_recomputed_error=forward_error,backward_NLL_recomputed_error=smooth_error,
          scored_paths=len(rs),prediction_sha256=digest(cohort+'-pred.npz'))
    Path('flow-verification.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':run()
