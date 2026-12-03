from run import *
TABLE=[(1,1,0,1),(3,1,0,1),(10,1,0,1),(.3,1,0,1),(3,.2,.2,1),(3,1,1,1),(10,.2,1,1),(3,1,.1,.2),(10,.3,.3,.2),(1,.3,.3,1)]
class Literal(Direct):
    def K(self,idx,S,H,E):
        blocks=super().K(idx,S,H,E)
        # Original published reference uses dose matching only in its first three kernels.
        dt=np.exp(-abs(H[:,None]-self.H)/24)
        u=tani(fp[idx],fp[self.ids])+tani(mo[idx],mo[self.ids])
        gate=(dose[idx]/(dose[idx]+.35))[:,None]*(dose[self.ids]/(dose[self.ids]+.35))
        blocks[3]=gate*(1+u)*dt
        return blocks
    def coeff(self,c):return np.r_[1.,c[1:],0.]
    def fit(self,c):
        g=np.einsum('i,ijk->jk',self.coeff(c),self.gram,dtype=float);g.flat[::len(g)+1]+=c[0]/self.w
        return solve(g,self.B,assume_a='pos')
    def apply(self,blocks,c,coef):
        return np.einsum('i,ijk->jk',self.coeff(c),blocks,dtype=float)@coef+self.shift
def literal(name):
    tr,va,te,refit=splitdefs()[name];work=PROJ/name
    ref=json.loads((work/'lock.json').read_text())['ref']
    m=Literal(tr);A,P=m.kernels(va)
    scores=[]
    for c in TABLE:
        w=m.fit(c);pred=m.apply(A,c,w);roll=m.apply(P,c,w);scores.append(objective(summary(va,region(va),pred,roll),ref))
    c=TABLE[np.argmin(scores)]
    if refit:m=Literal(np.sort(np.r_[tr,va]))
    w=m.fit(c);A,P=m.kernels(te);s=m.apply(A,c,w);p=m.apply(P,c,w);pi=region(te)
    np.savez_compressed(work/'literal-direct.npz',config=c,tr=m.tr,coef=w,ids=te,pi=pi,single=s,open=p,scores=scores)
    print(name,c,np.sqrt(groupscore(p,y[b[pi]],drug[b[pi]])),flush=True)
def cross(name,hold):
    tr,va,te,_=splitdefs()[name];trainrep= 'rep1' if hold=='rep2' else 'rep2'
    tr=tr[rep[tr]==trainrep];va=va[rep[va]==trainrep];te=te[rep[te]==hold]
    out=PROJ/'crossed'/f'{name}-{hold}';out.mkdir(parents=True,exist_ok=True)
    assert not set(f['group'][np.r_[tr,va]])&set(f['group'][te])
    _,conf,dconf=selected(tr,va,out)
    use=np.sort(np.r_[tr,va]);m=Fold(use);scoretest(use,te,m,conf,dconf,out,'test')
    (out/'DONE').write_text('complete')
if __name__=='__main__':
    if sys.argv[1]=='literal':
        for name in splitdefs():literal(name)
    else:
        for k in range(5):cross(f'fold{k}',sys.argv[1])
