"""Read archived holdout predictions only. Run from this directory."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
busch=root.parent/'lcw_midpoint_diagnosis100_20261203'
culture=root.parent/'lcw_culture30_20261203.n3DUWt'
def get(path):return json.loads(path.read_text())
def stats(true,pred):
    top=np.flatnonzero(abs(pred-pred.max())<=1e-9)
    value=true.max()-true[top].mean()
    costs=[]
    for a,b in itertools.combinations(range(len(true)),2):
        d=pred[a]-pred[b];cost=true[a]-true[b]
        costs.append(abs(cost)/2 if abs(d)<1e-9 else abs(cost) if d*cost<0 else 0)
    return np.array([value,np.mean(abs(true[top]-true.max())<=1e-9),np.mean(costs)])
def clone_check():
    c=get(busch/'cohort.json');held=c['held'];prot=[c['protocols'][x] for x in held]
    z=np.load(busch/'results/predictions.npz');sc=get(busch/'summary.json')['primary']['metrics']['mixed']
    controls=('common','direct','predicted','matched_predicted_swap','measured','matched_measured_swap')
    metrics={};err=0.
    def key(i,n):return 'primary_mixed_'+held[i]+'_0_'+n
    truth=[z[key(i,'common_truth')] for i in range(len(held))]
    for n in controls:
        vals=[]
        for i in range(len(held)):
            assert np.array_equal(z[key(i,n+'_truth')],truth[i])
            vals.append(np.mean([stats(truth[i],p) for p in z[key(i,n)]],axis=0))
        vals=np.mean(vals,axis=0)
        err=max(err,float(np.abs(vals-[sc[n][k] for k in ('regret','hit','pair_regret')]).max()))
        metrics[n]=vals.tolist()
    groups=[[i for i,g in enumerate(prot) if g==u] for u in sorted(set(prot))]
    floor=0
    for ids in groups:
        yy=np.array([truth[i] for i in ids])
        floor+=min((yy.max(1)-yy[:,a]).sum() for a in range(yy.shape[1]))/len(held)
        assert all(np.array_equal(z[key(ids[0],'predicted')],z[key(i,'predicted')]) for i in ids)
    pairvals=[]
    for pp in itertools.product(*(itertools.permutations(g) for g in groups)):
        v=[stats(truth[orig],z[key(src,'measured')][0])[2] for g,p in zip(groups,pp) for orig,src in zip(g,p)]
        pairvals.append(np.mean(v))
    pv=sum(q<=metrics['measured'][2]+1e-9 for q in pairvals)/len(pairvals)
    assert err<1e-10 and abs(floor-metrics['common'][0])<1e-10 and pv==.25
    return dict(clones=len(held),group_sizes=list(map(len,groups)),metrics_order=['menu_regret','menu_hit','pair_regret'],metrics=metrics,
                score_error=err,empirical_common_input_floor=floor,matched_permutations=len(pairvals),pair_permutation_p=pv)
def plate_check():
    z=np.load(culture/'predictions.npz');rr=list(csv.DictReader((culture/'rows.csv').open()))
    e=[i for i,r in enumerate(rr) if r['split']=='external']
    raw=np.array([float(r['m']) for r in rr]);pred=z['mid'][:,0];a=[];b=[]
    for key in sorted(set((rr[i]['plate'],rr[i]['hour'],rr[i]['a']) for i in e)):
        ids=[i for i in e if (rr[i]['plate'],rr[i]['hour'],rr[i]['a'])==key]
        a.extend(raw[ids]-raw[ids].mean());b.extend(pred[ids]-pred[ids].mean())
    a=np.array(a);b=np.array(b)
    contexts=get(culture/'scores.json')['external']['contexts']
    counts={}; checks=[]
    for ct in contexts:
        m=ct['models'];checks.append([m['world']['mse']<m[k]['mse'] for k in ('direct30','skip','wrong')])
    counts['correct_beats_all']=sum(all(s) for s in checks)
    counts['measured_beats_swapped']=sum(ct['models']['measured_trained']['mse']<ct['models']['wrong_measured']['mse'] for ct in contexts)
    counts.update(held_plates=len(contexts),held_wells=len(set((rr[i]['plate'],rr[i]['well']) for i in e)),within_stratum_r2=1-float(np.sum((a-b)**2)/np.sum(a*a)))
    assert counts['correct_beats_all']==0 and counts['measured_beats_swapped']==3 and abs(counts['within_stratum_r2']+.017)<.001
    return counts
def run():
    report=dict(plates=plate_check(),clones=clone_check(),culture_main=get(root/'culture-check/verification.json')['verified_numeric'],culture_supplement=get(root/'culture-check/supplement-verification.json'))
    (root/'receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':run()
