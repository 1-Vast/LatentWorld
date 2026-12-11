"""Finite-horizon observable subspaces for fixed transition and future RNA readout."""
from pathlib import Path
import sys,json
import numpy as np
from reuse import load,mu,metric,balance,windows

def main(formal,external,folder):
    out=Path(folder);w=np.load(out/'weights.npz');a=load(formal,w['panel'],w['readout']);ext=load(external,w['panel'],w['readout'])
    rates=w['rates'];grid=[0,1,2,4,8,16,32,64,96,128,160];summary={};arrays={}
    def trajectories(z,c,split):
        ws=[]
        for depth in (1,2,3):
            win=windows(z,depth)
            mask=z['split'][win[:,0]]==split
            if z is a:mask&=z['background_id'][win[:,0]]==c
            if mask.any():ws.append(win[mask])
        return ws
    for c in ('Cuomo','Jerber'):
        ref=w[c+'_time'],w[c+'_ref'];tag=f'{c}_1_True'
        mean,scale,coef=[w[tag+str(i)] for i in range(3)]
        C=coef[3:].T/(scale[None,:]*np.sqrt(len(scale)))
        def head(x,t,h):
            return np.c_[np.ones(len(t)),np.log1p(t/24),np.log1p(h/24),(x-mean)/scale/np.sqrt(len(scale))]@coef
        tr=trajectories(a,c,'train')
        possible_lags=sorted(set(float(v) for win in tr for v in (a['source_time_hours'][win[:,-1]]-a['source_time_hours'][win[:,0]])))
        O=np.vstack([C*np.exp(-rates*lag)[None,:] for lag in possible_lags])
        _,s,vt=np.linalg.svd(O,full_matrices=True)
        o=vt.T;rank=int(np.sum(s>np.finfo(float).eps*max(O.shape)*s[0]))
        # Static PCA uses the same training bags, with no time data in its basis or normalization.
        selected=tr[0][:,0];g=a['group_id'][selected];x=a['source'][selected];gw=balance(g);xc=x-gw@x
        vals,p=np.linalg.eigh((xc.T*gw)@xc);p=p[:,::-1]
        rng=np.random.default_rng(806);random=[np.linalg.qr(rng.normal(size=(len(rates),len(rates))))[0] for _ in range(12)]
        bases={'observable':o,'static_pca':p,**{f'random{n}':v for n,v in enumerate(random)}}
        null=float(np.linalg.norm(O@o[:,rank:])/max(np.linalg.norm(O),1e-15))
        arrays[c+'_O']=O;arrays[c+'_singular_values']=s;arrays[c+'_observable']=o;arrays[c+'_PCA']=p
        summary[c]={'matrix_rows':O.shape[0],'matrix_rank':rank,'lags':possible_lags,'null_fraction':null,'retained_energy':{str(k):float((s[:k]**2).sum()/(s**2).sum()) for k in sorted(set(grid+[rank]))}}
        # A single shared rank across all valid future horizons. Assays reference only real endpoints.
        def panel(z,split):
            res={};refs={}
            for win in trajectories(z,c,split):
                i,j=win[:,0],win[:,-1];t=z['source_time_hours'][i];last=z['source_time_hours'][j];h=z['elapsed_hours'][j]
                dev=z['source'][i]-mu(ref,t);end_ref=mu(ref,last);decay=np.exp(-(last-t)[:,None]*rates)
                full=head(end_ref+dev*decay,last,h);reference=head(end_ref,last,h); truth=z['response'][j]; mask=z['reader_mask'];g=z['group_id'][i]
                d=len(win.T)
                arr={}; res[str(d)]={}
                for mode,basis in bases.items():
                    coords=dev@basis
                    rec={};arr[mode]=rec
                    for k in sorted(set(grid+[rank])):
                        compact=coords[:,:k]@basis[:,:k].T
                        pred=reference+compact*decay@C.T
                        score=metric(pred,truth,g,mask)
                        dist=metric(pred,full,g,mask)['mean']
                        rec[k]=(score['mean'],dist)
                        if mode in ('observable','static_pca'):
                            arrays[f'{c}_{split}_{("external" if z is ext else "formal")}_{d}_{mode}_{k}']=pred
                    res[str(d)][mode]=rec
                refs[str(d)]={'count':len(i),'groups':len(np.unique(g)),'measured_genes':int(mask.sum())}
            return res,refs
        dev,_=panel(a,'val')
        def curve(mode):
            return {k:float(np.mean([v[mode][k][0] for v in dev.values()])) for k in grid}
        curves={m:curve(m) for m in bases}
        sel={m:min(grid,key=lambda k:curves[m][k]) for m in curves}
        summary[c]['validation_optima']=sel;summary[c]['validation_curve_observable']=curves['observable']
        k=sel['observable'];k99=int(np.searchsorted(np.cumsum(s*s)/sum(s*s),.99)+1)
        summary[c]['rank99']=k99
        for name,z in [(c,a)]+([('HUES8',ext)] if c=='Cuomo' else []):
            res,meas=panel(z,'test');summary[c][name]={}
            for d,rr in res.items():
                def tally(mode,k):return {'observed_RMSE':rr[mode][k][0],'model_RMSE':rr[mode][k][1]}
                rec=summary[c][name][d]={'counts':meas[d],'zero':tally('observable',0),'full':tally('observable',160),'obs_chosen':tally('observable',k),'PCA_same_rank':tally('static_pca',k),'PCA_tuned':tally('static_pca',sel['static_pca']),'at_math_rank':tally('observable',rank)}
                def rnd(rank):
                    return np.mean([rr[m][rank if rank is not None else sel[m]] for m in bases if m.startswith('random')],axis=0).tolist()
                rec['random_same_rank']=rnd(k);rec['random_tuned']=rnd(None)
                rec['matched_rank_curve']={str(j):{'observable':tally('observable',j),'PCA':tally('static_pca',j),'random_mean':rnd(j)} for j in grid}
                print(c,name,d,'k',k, 'full/zero/obs/pca/rnd',*(round(v,6) for v in (rec['full']['observed_RMSE'],rec['zero']['observed_RMSE'],rec['obs_chosen']['observed_RMSE'],rec['PCA_same_rank']['observed_RMSE'],rec['random_same_rank'][0])))
    np.savez_compressed(out/'rank_arrays.npz',**arrays)
    (out/'rank.json').write_text(json.dumps(summary,indent=1))

if __name__=='__main__':main(*sys.argv[1:])
