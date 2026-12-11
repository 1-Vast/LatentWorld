"""Equal-size padded ridge heads and exact legal swaps on recorded time windows."""
from pathlib import Path
import json
import numpy as np
from state import DATA,load,balance
ALPHAS=(.0003,.003,.03,.3)
def meansquare(v,y,g):
    e=((v-y)**2).mean(-1)
    return bygroup(e,g)
def bygroup(e,g):
    by={k:float(np.asarray(e)[g==k].mean()) for k in sorted(set(g))}
    return {'mse':float(np.mean(list(by.values()))),'by_group':by}
def main():
    S=np.load('states.npz');a=load(DATA,S['genes'],np.r_[S['Agenes'],S['Bgenes']]);out={};preds={};weights={};rng=np.random.default_rng(708)
    for c,d,k in [('Cuomo',2,1),('Cuomo',3,1),('Cuomo',3,2),('Jerber',2,1)]:
        prefix=f'{c}_{d}_';w=S[prefix+'paths'];i,m,j=w[:,0],w[:,k],w[:,-1]
        g=a['group_id'][i];s=a['split'][i];orig=a['source'][i];real=a['source'][m];generated=S[prefix+str(k)+'_F']
        t=a['source_time_hours'][i];tm=a['source_time_hours'][m];last=a['source_time_hours'][j]+a['elapsed_hours'][j];cond=np.c_[np.ones(len(i)),np.log1p(t/24),np.log1p((tm-t)/24),np.log1p((last-tm)/24)]
        tr=np.flatnonzero(s=='train');va=np.flatnonzero(s=='val');te=np.flatnonzero(s=='test');ww=balance(g[tr])
        assert np.array_equal(g[tr],a['group_id'][j[tr]])
        assert not set(g[te]).intersection(g[tr]) and not set(g[te]).intersection(g[va])
        def fit(name,y):
            mask={'A':(0,0),'B':(1,0),'C':(0,1),'D':(1,1),'F':(1,1)}[name]; z0=generated if name=='F' else real
            def build(ss,idx,var):
                blocks=[orig,ss];res=[cond[idx]]
                for visible,v,(mean,sd) in zip(mask,blocks,var):
                    res.append((v[idx]-mean)/sd/np.sqrt(160)*visible)
                return np.column_stack(res)
            mm=[]
            for v in (orig,z0):
                u=ww@v[tr];ss=np.sqrt(ww@((v[tr]-u)**2)).clip(.15);mm.append((u,ss))
            X=build(z0,tr,mm);Xv=build(z0,va,mm)
            options=[]
            for alpha in ALPHAS:
                B=np.linalg.solve((X.T*ww)@X+alpha*np.eye(X.shape[1]),(X.T*ww)@y[tr])
                options.append((meansquare(Xv@B,y[va],g[va])['mse'],alpha,B))
            vl,alpha,B=min(options,key=lambda o:o[0])
            def run(o,z,indices):
                res=[cond[indices]]
                for flag,dat,(mn,sd) in zip(mask,(o,z),mm):res.append(flag*(dat-mn)/sd/np.sqrt(160))
                return np.column_stack(res)@B
            return run,B,mm,alpha,[o[0] for o in options]
        for idx,task in enumerate(('main32','query32')):
            key=f'{c}_{d}_k{k}_{task}';y=a['response'][j,idx*32:(idx+1)*32];rec={};out[key]=rec;rec['scores']={};rec['validation']={}
            rec['meta']={'groups':len(set(g[te])),'windows':len(te),'features':int(cond.shape[1]+320),'training_rows':len(tr)}
            heads={}
            for name in ('A','B','C','D','F'):
                run,b,stats,al,vals=fit(name,y);heads[name]=run;weights[key+'_'+name]=b;weights[key+'_'+name+'_norm']=np.asarray(stats)
                rec['validation'][name]={'alpha':al,'risks':vals}
                pp=run(orig[te],generated[te] if name=='F' else real[te],te);rec['scores'][name]=meansquare(pp,y[te],g[te]);preds[key+'_'+name]=pp
            for name,head,zin in [('D_on_F','D',generated),('F_on_D','F',real),('D_on_ref','D',S[prefix+str(k)+'_ref']),('F_on_ref','F',S[prefix+str(k)+'_ref'])]:
                pp=heads[head](orig[te],zin[te],te);rec['scores'][name]=meansquare(pp,y[te],g[te]);preds[key+'_'+name]=pp
            errors=[];supported=[];num=0
            for pos,row in enumerate(te):
                legal=te[(g[te]!=g[row])&(t[te]==t[row])&(tm[te]==tm[row])&(last[te]==last[row])]
                if not len(legal):continue
                pp=heads['D'](np.broadcast_to(orig[row],(len(legal),orig.shape[1])),real[legal],np.full(len(legal),row))
                preds[key+f'_E_{pos}']=pp;preds[key+f'_partners_{pos}']=legal
                errors.append(((pp-y[row])**2).mean(1).mean());num+=len(legal);supported.append(pos)
            supported=np.array(supported);rec['scores']['E']=bygroup(errors,g[te][supported]);rec['scores']['D_match']=meansquare(preds[key+'_D'][supported],y[te][supported],g[te][supported])
            rec['pairs']={'directed':num,'windows_supported':len(supported),'candidate_denominators':[int(len(preds[key+f'_partners_{j}'])) for j in supported]}
            risk={name:row['mse'] for name,row in rec['scores'].items()}
            rec['delta']={'start_gain_A_minus_B':risk['A']-risk['B'],'observation_gain_B_minus_D':risk['B']-risk['D'],'history_given_mid_C_minus_D':risk['C']-risk['D'],'identity_E_minus_Dmatched':risk['E']-risk['D_match'],'retained_B_minus_F':risk['B']-risk['F'],'input_substitution_on_D':risk['D_on_F']-risk['D'],'reader_adaptation_on_F':risk['D_on_F']-risk['F'],'net_F_minus_D':risk['F']-risk['D'],'input_substitution_on_F':risk['F']-risk['F_on_D']}
            np.testing.assert_allclose(rec['delta']['net_F_minus_D'],rec['delta']['input_substitution_on_D']-rec['delta']['reader_adaptation_on_F'])
            preds[key+'_edges']=w[te]
            print(key,{n:round(risk[n],6) for n in ['A','B','C','D','E','F','D_on_F','F_on_D']},flush=True)
    Path('results.json').write_text(json.dumps(out,indent=1));np.savez_compressed('predictions.npz',**preds);np.savez_compressed('weights.npz',**weights)
if __name__=='__main__':main()
