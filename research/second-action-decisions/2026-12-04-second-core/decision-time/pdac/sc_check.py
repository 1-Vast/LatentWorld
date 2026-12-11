import argparse, itertools, json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--out',type=Path,required=True);args.add_argument('--relock',type=Path,required=True);args.add_argument('--official',type=Path,required=True)
    q=args.parse_args()
    p=np.load(q.out/'locked.npz'); pp=np.load(q.relock/'locked.npz')
    assert np.array_equal(p['patients'],pp['patients'])
    methods=[k for k in p.files if k!='patients']
    mx=0.;count=0
    for m in methods:
        assert p[m].shape==pp[m].shape and np.isfinite(p[m]).all()
        mx=max(mx,float(np.max(abs(p[m]-pp[m]))));count+=p[m].size
    assert mx==0.
    scores=json.loads((q.out/'sc-scored.json').read_text());src=np.load(q.official)
    order=src['pats'].astype(str).tolist();patients=p['patients'].astype(str).tolist()
    y=src['y'][:,[order.index(t) for t in patients]].transpose(1,0,2,3)
    digits={}
    for m in methods:
        rows=[]
        for i in range(len(patients)):
            rg=[]
            for c in range(5):
                truth=y[i,0,:,c]; pred=p[m][i,0,:,c]
                if not np.isfinite(truth).all():continue
                chosen=np.abs(pred-pred.max())<=1e-12
                rg.append(float(truth.max()-truth[chosen].mean()))
            if rg:rows.append(np.mean(rg))
        digits[m]=abs(float(np.mean(rows))-scores[m]['S_full']['regret'])
    comparisons={}
    for v in ['mean_rank1','mean_dispersion_rank1']:
        if v not in scores:continue
        others=['mean_rank1','common','common_rank1','mean_direct','mean_direct_centered','mean_additive','mean_dispersion_direct','mean_dispersion_direct_centered','mean_dispersion_additive','mean_dispersion_swapped']
        comparisons[v]={}
        for other in others:
            if other==v or other not in scores: continue
            ss=scores[v]['S_full']['patients'];ts=scores[other]['S_full']['patients']
            diff=[]; affected=0; pos=neg=tied=0; by={}
            for who in sorted(ss):
                d=[]
                for a,b in zip(ss[who],ts[who]):
                    assert a['post']==b['post'];affected+=a['choice']!=b['choice']
                    z=a['regret']-b['regret'];d.append(z)
                    pos+=z< -1e-9;neg+=z>1e-9;tied+=abs(z)<=1e-9
                by[who]=float(np.mean(d));diff.append(by[who])
            dx=np.array(diff); improved=int(np.sum(dx< -1e-9));hurt=int(np.sum(dx>1e-9))
            pval=float(binomtest(improved,improved+hurt,.5,alternative='two-sided').pvalue) if improved+hurt else 1.
            comparisons[v][other]=dict(delta=float(dx.mean()),patients_win_tie_loss=[improved,len(dx)-improved-hurt,hurt],menu_win_tie_loss=[int(pos),int(tied),int(neg)],choice_changes=affected,patient_differences=by,exact_sign_p=pval)
    final=dict(retrained_predictions=count,retrain_max_abs=mx,score_recheck_max_abs=max(digits.values()),comparisons=comparisons,methods={m:{k:dict(regret=v['regret'],hit=v['hit'],menus=v['menus']) for k,v in a.items()} for m,a in scores.items()})
    (q.out/'sc-check.json').write_text(json.dumps(final,indent=2))
    print('methods',len(methods),'patients',patients,'replay',count,mx, 'scoring',max(digits.values()))


if __name__=='__main__':
    main()

