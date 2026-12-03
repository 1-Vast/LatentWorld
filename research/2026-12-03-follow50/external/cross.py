"""Directional response transfer emulating source-trained predictors; no test refit."""
import csv, json,hashlib, pathlib, itertools
import numpy as np
def table(i):
    with open('raw/table%d.csv'%i) as f:return list(csv.DictReader(f))
def mat(i,col):
    return {(r['first_compound'],r['second_compound']):float(r[col]) for r in table(i)}
def metric(y,p):
    y,p=np.asarray(y),np.asarray(p); nz=abs(y)>1e-12
    return dict(n=len(y),rmse=float(np.sqrt(np.mean((y-p)**2))),
        signed_accuracy=float(np.mean((np.sign(y[nz])*np.sign(np.where(abs(p[nz])<1e-12,0,p[nz]))+1)/2)) if nz.any() else None,
        corr=float(np.corrcoef(y,p)[0,1]) if np.std(y)>1e-12 and np.std(p)>1e-12 else None)
def fold(a,b):
    return int.from_bytes(hashlib.sha256('\t'.join(sorted([a,b])).encode()).digest()[:4],'big')%5
def complete(y,mask):
    mu=y[mask].mean()
    M=mask.astype(float); v=np.where(mask,y,0.)
    # Additive two-way effects with two virtual reference observations per margin.
    f=np.zeros(len(y)); s=f.copy()
    for it in range(30):
        f=(v-M*(mu+s[None,:])).sum(1)/(M.sum(1)+2)
        s=(v-M*(mu+f[:,None])).sum(0)/(M.sum(0)+2)
    base=mu+f[:,None]+s[None,:]
    res=np.where(mask,y-base,0.)
    work=res.copy()
    for it in range(8):
        u,vh,v=np.linalg.svd(work,full_matrices=False)
        low=(u[:,:8]*vh[:8])@v[:8]
        work=np.where(mask,res,low)
    return {'zero':np.zeros_like(y),'last':np.broadcast_to((mu+s)[None,:],y.shape),'additive':base,'rank8':base+low,'observed_source':y}

def main():
    d=[mat(i,'synergy_measure') for i in (1,2)]
    names=sorted(set(x for k in d[0] for x in k)); idx={a:i for i,a in enumerate(names)}
    independent={c:{} for c in ['AsPC1','BXPC3','Capan1','DAN_G']}
    unresolved=[]
    by_label={a+'_'+b:(a,b) for a,b in d[0]}
    for r in table(3):
        key=by_label.get(r['pretreatment_treatment'])
        if key is None: unresolved.append(r['pretreatment_treatment']); continue
        for c in independent:
            v=r[c]
            if v and v!='NA': independent[c][key]=float(v)
    audits=[]
    for i in (0,1):
        v=mat(i+4,'synergy_mean')
        common=set(v)&set(d[i]); diff=np.array([v[k]-d[i][k] for k in common])
        audits.append(dict(file=i+4,count=len(v),overlap=len(common),equal_within_1e_8=int(np.sum(abs(diff)<1e-8)),max_abs=float(abs(diff).max())))
    ys=np.array([[[dd.get((a,b),np.nan) for b in names] for a in names] for dd in d])
    fs=np.array([[fold(a,b) for b in names] for a in names])
    orderpairs=[tuple(p) for p in itertools.combinations(names,2)]
    outputs={};rows=[]
    for src in [0,1]:
        caches={}
        for k in range(5):
            cache=complete(ys[src],(fs!=k)&np.isfinite(ys[src]))
            for mode,arr in cache.items(): caches.setdefault(mode,np.zeros_like(arr))[fs==k]=arr[fs==k]
        targets={['PANC1','A375'][src]:d[1-src],**independent}
        for study,out in targets.items():
            pairs=[(a,b) for a,b in orderpairs if (a,b) in out and (b,a) in out and np.isfinite(out[a,b]+out[b,a])]
            present=[(a,b) for a,b in out if a in idx and b in idx and np.isfinite(out[a,b])]
            result={}
            for mode,arr in caches.items():
                x=[];y=[]
                for a,b in pairs:
                    q=arr[idx[a],idx[b]]-arr[idx[b],idx[a]]
                    if np.isfinite(q):
                        obs=out[a,b]-out[b,a];x.append(obs);y.append(q)
                        rows.append((['A375','PANC1'][src],study,mode,idx[a],idx[b],obs,q,'order'))
                directed=[(out[a,b],arr[idx[a],idx[b]]) for a,b in present if np.isfinite(arr[idx[a],idx[b]])]
                result[mode]={'order':metric(x,y) if x else None,'directed':metric(*np.array(directed).T)}
                if study in independent:
                    for a,b in present:
                        p=arr[idx[a],idx[b]]
                        if np.isfinite(p): rows.append((['A375','PANC1'][src],study,mode,idx[a],idx[b],out[a,b],p,'directed'))
            outputs[['A375','PANC1'][src]+'→'+study]=result
    with open('cross_predictions.csv','w') as f:
        w=csv.writer(f);w.writerow(['source','target','model','i','j','actual','prediction','task']);w.writerows(rows)
    out=dict(endpoints='published schedule synergy measure; not viability',counts=[len(i) for i in d],source_nonfinite=[int(np.size(y)-np.isfinite(y).sum()) for y in ys],selection_table3=len(table(3)),unmatched_table3=unresolved,table45_comparison=audits,scores=outputs)
    pathlib.Path('cross_scores.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
    for key,v in outputs.items():
        print(key,[(n,(round(m['order']['rmse'],4),round(m['order']['signed_accuracy'],4),m['order']['n']) if m['order'] else None,m['directed']['n']) for n,m in v.items()])
    print(audits,'unmatched',unresolved)
if __name__=='__main__': main()
