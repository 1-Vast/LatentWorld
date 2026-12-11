"""Complete-menu historical oracle and technical leave-one-reading-out choices."""
import sys,json
from pathlib import Path
import numpy as np
src=Path(sys.argv[1])
summary={}
def weights(a):
    # Equal randomization over numerical ties; axis is complete drug menu.
    ties=np.isclose(a,a.max(-1,keepdims=True),rtol=0,atol=1e-12)
    return ties / ties.sum(-1,keepdims=True)
for name in ('CHLA9','A673'):
    with np.load(src/f'{name}_predictions.npz') as z:
        y=z['reps'];ids=z['groups'];n,s,a,r=y.shape
    assert r==3 and np.isfinite(y).all()
    truth=y.mean(-1);wc=weights(truth.mean(0));wi=weights(truth)
    gain=(truth*(wi-wc[None])).sum(-1)
    stage_names=json.loads((src/'summary.json').read_text())[name]['stages']
    result=dict(lineages=n,stages=stage_names,actions=a,readings=r,oracle_gap=float(gain.mean()),
                oracle_gap_by_stage=dict(zip(stage_names,gain.mean(0).tolist())),
                oracle_gap_by_origin=dict(zip(ids,gain.mean(1).tolist())),
                oracle_ties={'stage':int(np.sum((wc>0).sum(-1)>1)),'individual':int(np.sum((wi>0).sum(-1)>1))})
    tech=[]
    for k in range(r):
        score=y[...,k]; choose=np.delete(y,k,axis=-1).mean(-1)
        indiv=weights(choose);common=weights(choose.mean(0)); excl=weights((choose.sum(0)-choose)/(n-1))
        gap=(score*(indiv-common[None])).sum(-1)
        gap_excl=(score*(indiv-excl)).sum(-1)
        winner=weights(score);floor=score.max(-1)
        baseline=floor-(score*common[None]).sum(-1)
        personal=floor-(score*indiv).sum(-1)
        overlap=(indiv*(common>0)).sum(-1)
        tech.append(dict(held_reading=k+1,
                    gain=float(gap.mean()),gain_excluding_self_from_common=float(gap_excl.mean()),
                    common_regret=float(baseline.mean()),personal_regret=float(personal.mean()),
                    gain_by_stage=dict(zip(stage_names,gap.mean(0).tolist())),
                    personal_top_hit_on_held_reading=float((indiv*(winner>0)).sum(-1).mean()),
                    common_vs_personal_action_different_probability=float((1-(indiv*common).sum(-1)).mean()),
                    changed_by_stage=dict(zip(stage_names,(1-(indiv*common).sum(-1)).sum(0).tolist())),
                    ties={'individual':int(np.sum((indiv>0).sum(-1)>1)),'common':int(np.sum((common>0).sum(-1)>1))}))
    result.update(tech=tech)
    result['crossrep_average']={key:float(np.mean([q[key] for q in tech])) for key in ('common_regret','personal_regret','gain','gain_excluding_self_from_common','personal_top_hit_on_held_reading','common_vs_personal_action_different_probability')}
    result['crossrep_gain_by_stage']={sg:float(np.mean([q['gain_by_stage'][sg] for q in tech])) for sg in stage_names}
    assert np.isclose(result['crossrep_average']['gain'],result['crossrep_average']['common_regret']-result['crossrep_average']['personal_regret'])
    summary[name]=result
(src/'action_space.json').write_text(json.dumps(summary,indent=2))
for n,d in summary.items():print(n, d['oracle_gap'],d['oracle_gap_by_stage'],d['crossrep_average'],d['crossrep_gain_by_stage'])
