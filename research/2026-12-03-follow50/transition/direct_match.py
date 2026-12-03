"""Absolute endpoint rival with equivalent origins, elapsed time, actions, and measured path endpoints."""
import numpy as np
from scipy.linalg import solve
from study import x,y,h,dose,bg,fp,mo,drug,a,b,tani,region,groupscore
GRID=[(lam,bk,ak,ev) for bk,ak,ev in ((1,1,0),(.25,1,1),(1,.15,1)) for lam in (.3,1.,3.,10.,30.)]
class Direct:
    def __init__(self,tr):
        pi=region(tr);i,j=a[pi],b[pi];self.tr=tr;self.ids=np.r_[tr,j,j]
        self.s=np.r_[x[tr],x[i],y[i]];self.H=np.r_[h[tr],h[j],h[j]-h[i]]
        self.E=np.r_[np.zeros(len(tr)),np.ones(len(i)),np.full(len(i),2)]
        self.w=np.r_[np.ones(len(tr)),np.full(2*len(i),.25*len(tr)/max(1,len(i)))]
        self.sd=x[tr].std(0).clip(.15);self.shift=y[tr].mean(0);self.B=y[self.ids]-self.shift
        self.gram=self.K(self.ids,self.s,self.H,self.E)
    def K(self,idx,S,H,E):
        tx=self.s/self.sd;zx=S/self.sd
        d=((tx*tx).sum(1)[None,:]+(zx*zx).sum(1)[:,None]-2*zx@tx.T).clip(0)
        ks=np.exp(-d/(2*x.shape[1]));dt=np.exp(-abs(H[:,None]-self.H)/24)
        u=tani(fp[idx],fp[self.ids])+tani(mo[idx],mo[self.ids])
        gate=(dose[idx]/(dose[idx]+.35))[:,None]*(dose[self.ids]/(dose[self.ids]+.35))
        kd=np.exp(-abs(np.log1p(10*dose[idx,None])-np.log1p(10*dose[self.ids]))/1.5)
        st=bg[idx,None]==bg[self.ids]
        p=gate*(1+u)*(1+kd);event=(E[:,None]==self.E)
        return np.stack([1.+st+ks+dt+p,p*st,p*ks,p*dt,(1+p)*event]).astype('float32')
    def kernels(self,ii):
        pi=region(ii);i,j=a[pi],b[pi];return self.K(ii,x[ii],h[ii],np.zeros(len(ii))),self.K(j,x[i],h[j],np.ones(len(j)))
    def fit(self,c):
        p=np.r_[1.,c[1],c[2],1.,c[3]]
        g=np.einsum('i,ijk->jk',p,self.gram,dtype=float);g.flat[::len(g)+1]+=c[0]/self.w
        return solve(g,self.B,assume_a='pos')
    def apply(self,blocks,c,coef):
        p=np.r_[1.,c[1],c[2],1.,c[3]]
        return np.einsum('i,ijk->jk',p,blocks,dtype=float)@coef+self.shift
