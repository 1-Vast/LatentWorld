import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from run import GRID, kernel, item

PERM=np.array([np.random.RandomState(347+c).permutation(10) for c in range(5)]).T


def truncated(x,k):
    u,s,v=np.linalg.svd(x,full_matrices=False)
    return (u[...,:k]*s[...,:k][...,None,:])@v[...,:k,:]


def completion(initial,observed,mask,rank):
    z=truncated(initial,rank)
    # Preserve the direct prediction for unobserved combinations. Project the observed anchors
    # toward the new patient's measured contrasts, using the same rule for rank and controls.
    if np.any(mask):
        for _ in range(8):
            z=truncated(np.where(mask,(observed+z)/2,(initial+z)/2),rank)
    return z


class Study:
    def __init__(self,y,x,context):
        self.y=y; self.x=x; self.context=context;self.all=tuple(range(y.shape[1]))

    def observed(self,c):
        m=np.zeros((10,5),bool); s=(c+1)%5
        if self.context=='probe2':m[:2,s]=True
        elif self.context=='cross12':m[:,s]=True;m[:2,c]=True
        return m

    def inputs(self,c):
        m=self.observed(c)
        if self.context=='rna':return self.x
        return np.concatenate((self.y[0,:,m].T,self.y[1,:,m].T),axis=1)

    def eligible(self,c):
        x=self.inputs(c)
        return [a for a in self.all if np.isfinite(x[a]).all()]

    def menu(self,c):
        return np.arange(2,10) if self.context=='cross12' else np.arange(10)

    @lru_cache(None)
    def fold(self,tr,h,c):
        ii=list(tr); x=self.inputs(c); a=x[ii]; b=x[h:h+1]
        # Equal treatment of probe G and S scales, training subjects only. RNA features keep their
        # native log-CPM differences; scaling each of 2,014 genes on nine people is unstable.
        if self.context!='rna':
            scale=np.maximum(np.std(a,axis=0),.01);a=a/scale;b=b/scale
        ty=self.y[:,ii]
        base=np.nanmean(ty,axis=1)
        flat=(ty-base[:,None]).transpose(1,0,2,3).reshape(len(ii),-1)
        flat=np.nan_to_num(flat)
        direct=[]
        for family in ['linear','rbf']:
            k,cross=kernel(a,b,family)
            kc=k-k.mean(axis=0)[None,:]-k.mean(axis=1)[:,None]+k.mean()
            cc=cross-k.mean(axis=0)[None,:]-cross.mean(axis=1,keepdims=True)+k.mean()
            for alpha in (.03,.3,3.):
                pr=cc@np.linalg.solve(kc+alpha*np.eye(len(k)),flat-flat.mean(axis=0))+flat.mean(axis=0)
                direct.append(pr.reshape(base.shape)+base)
        direct=np.stack(direct)
        dd=direct[:,1]-direct[:,0]
        mask=self.observed(c); obs=np.zeros(mask.shape)
        if np.any(mask):
            obs[mask]=self.y[1,h][mask]-self.y[0,h][mask]
        def with_d(d):
            return np.stack((direct[:,1,:,c]-d,direct[:,0,:,c]+d,d),axis=1)
        # A joint unconstrained identity with linear heads gives exactly the direct estimator.
        data={'direct':with_d(dd[:,:,c]),'common':np.stack((base[0,:,c],base[1,:,c],(base[1]-base[0])[:,c]))[None]}
        additive=dd.mean(axis=2,keepdims=True)+dd.mean(axis=1,keepdims=True)-dd.mean(axis=(1,2),keepdims=True)
        data['additive_same_info']=with_d(additive[:,:,c])
        common_d=truncated(base[1]-base[0],1)[:,c]
        data['common_rank1']=np.stack((base[1,:,c]-common_d,base[0,:,c]+common_d,common_d))[None]
        col=np.arange(5)
        for mode,rank in [('rank1',1),('rank2',2),('permuted1',1)]:
            if mode=='permuted1':
                proj=completion(dd[:,PERM,col],obs[PERM,col],mask[PERM,col],1)
                proj=proj[:,np.argsort(PERM,axis=0),col]
            else:
                proj=completion(dd,obs,mask,rank)
            data[mode]=with_d(proj[:,:,c])
        near=np.argsort(((a-b)**2).sum(axis=1))[:3]
        kn=np.nanmean(ty[:,near],axis=1)
        kn=np.where(np.isfinite(kn),kn,base)
        data['knn']=np.stack((kn[0,:,c],kn[1,:,c],(kn[1]-kn[0])[:,c]))[None]
        zero=np.zeros(10)
        data['zero_synergy']=np.stack((zero,(base[1]-base[0])[:,c],(base[1]-base[0])[:,c]))[None]
        if self.context=='cross12':
            s=(c+1)%5; ref=obs[:,s]; ar=ref[:2]; ac=obs[:2,c]
            slope=ac@ar/max(1e-12,ar@ar)
            difference=ac.mean()-ar.mean()
            historic=ty[1]-ty[0]
            histor_r,histor_c=historic[:,:,s].ravel(),historic[:,:,c].ravel()
            ok=np.isfinite(histor_r+histor_c)
            historical=histor_r[ok]@histor_c[ok]/max(1e-12,histor_r[ok]@histor_r[ok])
            for name,d in [('calibrated_product',slope*ref),('calibrated_additive',ref+difference),('reference_copy',ref),('historical_scale',historical*ref)]:
                data[name]=with_d(np.broadcast_to(d,(len(direct),10)))
        return data

    def outer(self,h,c,with_selection=False):
        tr=tuple(i for i in self.eligible(c) if i!=h)
        out=self.fold(tr,h,c);menu=self.menu(c)
        training={n:np.zeros((len(arr),3,2)) for n,arr in out.items()}
        for j in tr:
            inner=tuple(i for i in tr if i!=j)
            alternative=self.fold(inner,j,c)
            s,g=self.y[:,j,menu,c]
            for key,v in alternative.items():
                vals=v[:,:,menu]
                for z,truth in enumerate([s,g,g-s]):
                    ok=np.isfinite(truth)
                    if not ok.any():continue
                    mse=np.mean((vals[:,z,ok]-truth[ok])**2,axis=1)
                    if z==2:
                        loss=mse
                    else:
                        mx=vals[:,z,ok].max(axis=1,keepdims=True)
                        winners=np.isclose(vals[:,z,ok],mx,atol=1e-12,rtol=0)
                        loss=truth[ok].max()-(winners@truth[ok])/winners.sum(axis=1)
                    training[key][:,z,0]+=loss
                    training[key][:,z,1]+=mse
        tested={}; selections={}
        for n,v in out.items():
            scores=training[n]
            selections[n]=[min(range(len(v)),key=lambda k:tuple(scores[k,z])) for z in range(3)]
            tested[n]=np.array([v[k,z] for z,k in enumerate(selections[n])])
        return (tested,selections) if with_selection else tested


def metrics(st,pred):
    out={}; true=np.concatenate((st.y,(st.y[1]-st.y[0])[None]))
    for nm,arr in pred.items():
        pp={};nmenu=0
        for h in st.all:
            rows=[]
            for c in range(5):
                menu=st.menu(c)
                v=arr[:,h][:,menu,c]; t=true[:,h][:,menu,c]
                if not np.isfinite(v).all() or not np.isfinite(t).all():continue
                f=item(t[0],v[0]);g=item(t[1],v[1]);rows.append([f['regret'],f['hit'],g['regret'],g['hit'],np.mean((v[2]-t[2])**2)])
            if rows:
                pp[str(h)]=np.mean(rows,axis=0).tolist()
                nmenu+=len(rows)
        values=np.stack(list(pp.values()));stats=values.mean(axis=0)
        out[nm]=dict(patient_metrics=pp,n_patients=len(pp),menus=nmenu,S_regret=stats[0],S_hit=stats[1],G_regret=stats[2],G_hit=stats[3],D_rmse=np.sqrt(stats[4]))
    return out


def main():
    src=np.load('data.npz')
    final={};raw={}
    for context in ['rna','probe2','cross12']:
        st=Study(src['y'],src['rna'],context)
        arr={}
        for c in range(5):
            for h in st.eligible(c):
                for nm,row in st.outer(h,c).items():
                    if nm not in arr:arr[nm]=np.full((3,17,10,5),np.nan)
                    arr[nm][:,h,:,c]=row
        final[context]=metrics(st,arr)
        raw.update({context+'_'+k:v for k,v in arr.items()})
        st.fold.cache_clear()
        for k,v in final[context].items():
            print(context,k,v['n_patients'],v['menus'],round(v['S_regret'],5),round(v['G_regret'],5),round(v['D_rmse'],5),flush=True)
    Path('bliss-results.json').write_text(json.dumps(final,indent=2,allow_nan=False))
    np.savez_compressed('bliss-predictions.npz',**raw)


if __name__=='__main__':
    main()

