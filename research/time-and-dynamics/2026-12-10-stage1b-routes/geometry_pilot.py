"""Independent static atlas soft tangent diagnostic on frozen temporal edges."""
import json, sys
from pathlib import Path
import numpy as np
import h5py
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def sample_static(file, genes):
    rng=np.random.default_rng(101)
    with h5py.File(file) as f:
        raw=f['raw/X']; var=f['raw/var']; ids=var[var.attrs['_index']].asstr()[:]; lookup={g:i for i,g in enumerate(ids)}
        measured=np.array([g in lookup for g in genes]); cols=[lookup[g] for g in genes[measured]]
        primary=f['obs/is_primary_data'][:].astype(bool); ptr=raw['indptr'][:]; ix=[]; rows=[]
        for block in np.sort(rng.choice(len(primary)//256,64,replace=False)):
            start=256*block; stop=start+256; a,b=ptr[[start,stop]]
            sub=csr_matrix((raw['data'][a:b],raw['indices'][a:b],ptr[start:stop+1]-a),shape=(256,len(ids)))
            use=np.flatnonzero(primary[start:stop]); n=min(64,len(use)); take=rng.choice(use,n,replace=False); mat=sub[take]; total=np.asarray(mat.sum(1)).ravel()
            nonzero=total>0; mat=mat[nonzero]; take=take[nonzero];total=total[nonzero]
            data=np.zeros((len(take),len(genes)),np.float32);data[:,measured]=np.log1p(mat[:,cols].toarray()*10000./total[:,None]); rows.extend(data); ix.extend(start+take)
    return np.array(rows),measured,np.array(ix)


def components(x,rank):
    centered=x-x.mean(0); return np.linalg.eigh(centered.T@centered)[1][:,-rank:]


def ridge(x,y):
    m=x.mean(0); s=np.maximum(x.std(0),.05);z=(x-m)/s;offset=y.mean(0)
    w=np.linalg.solve(z.T@z+len(z)*.1*np.eye(z.shape[1]),z.T@(y-offset)); return m,s,w,offset


def main(root):
    out=root/'geometry';out.mkdir(exist_ok=True); archive=np.load(root/'large/temporal/edges.npz'); genes=archive['feature_names']; atlas=Path('/root/autodl-tmp/lcw_corpora_20261204/atlas'); ref=next(atlas.glob('0129*.h5ad')); static,observed,original=sample_static(ref,genes);source=archive['source_x'];target=archive['target_x'];sv=archive['source_valid'];tv=archive['target_valid'];summary={};rng=np.random.default_rng(128)
    def means(bags,ok):return (bags*ok[:,:,None]).sum(1)/ok.sum(1)[:,None]
    for cohort in ('Cuomo','Jerber'):
        ids=np.flatnonzero(archive['background_id']==cohort);tr=archive['split'][ids]=='train';te=archive['split'][ids]=='test';grp=archive['group_id'][ids];donor=archive['source_canonical_donor_id'][ids];assert set(grp[tr]).isdisjoint(grp[te]);assert set(donor[tr]).isdisjoint(donor[te]); h=archive['elapsed_hours'][ids]; t=archive['source_time_hours'][ids];common=observed&archive['source_observed'][ids].all(0)&archive['target_observed'][ids].all(0)
        # Choose shared genes solely from the external static sample. Frozen Euclidean expression axes.
        candidates=np.flatnonzero(common);sel=candidates[np.argsort(static[:,candidates].var(0))[-64:]]; refx=static[:,sel].astype(float);tree=cKDTree(refx); X=means(source[ids][:,:,sel],sv[ids]);Y=means(target[ids][:,:,sel],tv[ids]);delta=Y-X;features=np.c_[X,np.log1p(h),np.log1p(t)];m,s,w,off=ridge(features[tr],delta[tr]);pred=(features-m)/s@w+off
        # Hold schedule-specific population mean fixed; restrict only the learned culture-specific residual.
        average=np.stack([delta[tr&(t==a)&(h==b)].mean(0) for a,b in zip(t,h)]);res=pred-average; targetres=delta-average
        # Geometry at observed population mean in static RNA coordinates; mismatch from cell to bag level explicit.
        _,neighbors=tree.query(X,k=128);local=np.stack([components(refx[n],8) for n in neighbors]);global_pc=components(refx,8);random=components(rng.normal(size=(512,64)),8);wrong=np.stack([components(refx[tree.query(refx[i],k=128)[1]],8) for i in rng.choice(len(refx),len(X),replace=False)])
        receipt={}; saved={}; bases={'local':local,'global':np.broadcast_to(global_pc,local.shape),'random':np.broadcast_to(random,local.shape),'wrong_neighborhood':wrong};amps={k:np.einsum('ndk,nd->nk',v,res) for k,v in bases.items()};projected={k:np.einsum('ndk,nk->nd',v,amps[k]) for k,v in bases.items()}
        for name,d in {'common':average,'unrestricted':pred,'isotropic':average+.5*res,**{k:average+.5*(res+v) for k,v in projected.items()}}.items():
            errors=np.mean((d-delta)**2,axis=1);by={str(g):float(np.sqrt(errors[te&(grp==g)].mean())) for g in np.unique(grp[te])};receipt[name]={'rmse':float(np.mean(list(by.values()))),'group_rmse':by};saved[name]=d[te];
            if name in bases:
                ratio=np.sum(np.einsum('ndk,nd->nk',bases[name],targetres)**2,axis=1)/np.maximum(1e-12,np.sum(targetres**2,axis=1));receipt[name]['explained_fraction']=float(np.mean([ratio[te&(grp==g)].mean() for g in np.unique(grp[te])]))
        np.savez_compressed(out/(cohort+'.npz'),**saved,observed_delta=delta[te],group=grp[te],indices=ids[te],train_ridge_weights=w,train_ridge_mean=m,train_ridge_scale=s,train_ridge_offset=off,panelsel=sel,external_rows=original,**{'basis_'+k:v for k,v in bases.items()});summary[cohort]={'external_atlas':ref.stem,'external_cells':len(refx),'train_edges':int(tr.sum()),'test_edges':int(te.sum()),'test_donors':len(set(donor[te])),'test_cultures':len(set(grp[te])),'methods':receipt}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({c:{k:round(v['rmse'],6) for k,v in r['methods'].items()} for c,r in summary.items()}))

if __name__=='__main__': main(Path(sys.argv[1]))
