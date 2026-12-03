from study import *
import itertools
from collections import defaultdict
R=PROJ;folder_names=['fixed','repeat']+[f'fold{j}' for j in range(5)]+[f'crossed/fold{k}-{r}' for k in range(5) for r in ('rep1','rep2')]
rx=np.load('rawcheck.npz');Y=rx['y'];X=rx['x']
used_half=halves['target']
def rm(a,b):return float(np.sqrt(np.square(a-b).mean()))
def pearson(a,b):
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True);d=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    ok=d>1e-12
    return float(((a[ok]*b[ok]).sum(1)/d[ok]).mean()) if ok.any() else None
def expect(a,b,rows):
    ar=np.array([[np.mean(np.square(a[rows==k]-b[rows==k]))] for k in sorted(set(rows))])
    return ar.mean().item()
def eq(a,b):
    assert np.isfinite(a) and abs(a-b)<1e-5,(a,b)
    diffs.append(abs(a-b))
def bootstrap(data):
    v=np.asarray(data);ix=np.random.default_rng(1421).integers(0,len(v),(5000,len(v)));dist=v[ix].mean(1)
    return dict(mean=float(v.mean()),lo=float(np.quantile(dist,.025)),hi=float(np.quantile(dist,.975)),wins=int((v<0).sum()),n=len(v))
def testpaths(fn):
    p=np.load(R/fn/'test.npz');pi=p['pi'];i,j=a[pi],b[pi];groups=drug[j]
    score={};bydrug={};cols=['open','v0open','directopen','swapped','swap_rep','restart','carry','common','straight']
    if (R/fn/'literal-direct.npz').exists():cols+=['literaldirect']
    preds={}
    for m in cols:
        pred=(p[m] if m!='literaldirect' else np.load(R/fn/'literal-direct.npz')['open'])
        preds[m]=pred
        score[m]=float(np.sqrt(expect(pred,Y[j],groups)))
    if not p['mate'].all():score.pop('swap_rep')
    for g in np.unique(groups):
        u=groups==g;bydrug[str(g)]={k:rm(preds[k][u],Y[j][u]) for k in score}
    curves[str(fn)]={'scores':score,'n':len(pi),'drugs':len(np.unique(groups)), 'physical_pairs':len(set(zip(f['label'][i,2],f['label'][j,2]))),'bydrug':bydrug}
    # Construct the same-dose two-action versus two-repeat contrast only if both arms share both plates within each repeat.
    pool=defaultdict(dict)
    for r in sorted(np.unique(rep[i])):
        for pp in sorted(set(zip(f['label'][i[rep[i]==r],2],f['label'][j[rep[i]==r],2]))):
            for q in np.unique(dose[i]):
                take=np.flatnonzero((rep[i]==r)&(f['label'][i,2]==pp[0])&(f['label'][j,2]==pp[1])&(dose[i]==q))
                for v,w in itertools.combinations(sorted(take,key=lambda k:drug[i[k]]),2):
                    if drug[i[v]]!=drug[i[w]]:pool[(str(drug[i[v]]),str(drug[i[w]]),float(q))].setdefault(str(r),(v,w))
    data=[(k,r['rep1']+r['rep2']) for k,r in pool.items() if 'rep1' in r and 'rep2' in r]
    if not data:return
    ix=np.array([v for _,v in data]);truth=contrasts(Y[j],ix)
    half1=contrasts(used_half[j,0],ix);half2=contrasts(used_half[j,1],ix)
    per={};full_preds={}
    for m in cols:
        d=contrasts(preds[m],ix)
        per[m]=dict(rmse=rm(d,truth),cor=pearson(d,truth),half1=pearson(d,half1),half2=pearson(d,half2),
                    norm_ratio=float(np.linalg.norm(d)/np.linalg.norm(truth)))
        full_preds[m]=d
    remaining=dict(n=len(ix),drug_pairs=len(set((v,w) for (v,w,_) in (a[0] for a in data))),
                   zero=rm(truth,0),half_correlation=pearson(half1,half2),models=per)
    hist[str(fn)]=remaining
    np.savez_compressed(R/fn/'repeat-contrast.npz',truth=truth,half1=half1,half2=half2,idx=ix,pair=np.array([v for v,_ in data]),**full_preds)
curves={};hist={};diffs=[]
for fn in folder_names:
    work=R/fn;L=json.loads((work/'lock.json').read_text());q=np.load(work/'test.npz')
    t=q['ii'];tr=q['training'];assert not set(drug[t])&set(drug[tr])
    if fn.startswith('crossed') or fn=='repeat':
        assert len(np.unique(rep[t]))==1 and not set(rep[t])&set(rep[tr]) and not set(f['group'][t])&set(f['group'][tr])
    v=L['val'];dev=np.load(work/'development.npz');assert np.array_equal(v,dev['ids']);ref=L['ref']
    start=1.;cur=dev['base_single'];cc=dev['base_open']
    for e in L['rounds']:
        key=str(e['round']);p=dev[key+'_single'];ep=dev[key+'_open'];pi=dev['pi'];I=select_cases(WITHIN,v);J=select_cases(CROSS,v)
        vals=[expect(ep,Y[b[pi]],drug[b[pi]]),None if not len(I) else np.mean((contrasts(Y[v],I)-contrasts(p,I))**2),None if not len(J) else np.mean((contrasts(Y[v],J)-contrasts(p,J))**2),expect(p,Y[v],drug[v])]
        z=objective(vals,ref);eq(start,e['before']);eq(z,e['score']);eq(max(np.abs(cur-p).max(),np.abs(cc-ep).max()),e['movement']);assert e['movement']>1e-10
        if e['accepted']:start=z;cur=p;cc=ep
    sc=json.loads((work/'test.json').read_text());pi=q['pi'];I=select_cases(WITHIN,t);J=select_cases(CROSS,t)
    for k,s,en in [('old','v0single','v0open'),('selected','single','open'),('direct','directsingle','directopen')]:
        v=q[s]
        eq(expect(q[en],Y[b[pi]],drug[b[pi]]),sc[k][0]);eq(expect(v,Y[t],drug[t]),sc[k][3])
        for kk,ii in [(1,I),(2,J)]:
            if len(ii):eq(np.mean(np.square(contrasts(v,ii)-contrasts(Y[t],ii))),sc[k][kk])
    for k in ['carry','common','restart','swapped','swap_rep','straight']:eq(expect(q[k],Y[b[pi]],drug[b[pi]]),sc[k])
    testpaths(fn)
def composite(names):
    tags=list(curves[names[0]]['scores']);mean={k:float(np.mean([curves[n]['scores'][k] for n in names])) for k in tags}
    rlist=[r for n in names for r in curves[n]['bydrug'].values()]
    comp={k:bootstrap([row['open']-row[k] for row in rlist]) for k in tags if k!='open'}
    return dict(macrofold=mean,differences_per_drug=comp)
results={'five':composite([f'fold{i}' for i in range(5)]),'rep1':composite([f'crossed/fold{i}-rep1' for i in range(5)]),'rep2':composite([f'crossed/fold{i}-rep2' for i in range(5)]),'paths':curves,'within_history':hist}
for name in ['five','rep1','rep2']:
    print(name,results[name]['macrofold'],flush=True)
print('actual history:',[(k,d['n'],round(d['zero'],5),round(d['models']['open']['rmse'],5),round(d['half_correlation'],3)) for k,d in hist.items()])
savej('summary.json',results);savej('verification.json',dict(scalars=len(diffs),max_abs=float(max(diffs)),valid_new_rounds=15,total_new_fit_comparisons=15*len(folder_names),source=json.load(open('rawcheck.json'))))
