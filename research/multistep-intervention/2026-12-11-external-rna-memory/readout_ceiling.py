"""Post-hoc W4 error attributable to a fixed RNA readout, and to shared versus branch means."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


METHODS={
    'secant3_rotate_off_pooled_single_flow':'secant3',
    'early3_rotate_off_pooled_single_flow':'early3',
    'secant3_ordinary_off_pooled_single_flow':'secant3',
    'gated_off_pooled':'gate',
    'direct_last_action':None,
    'direct_W3_path_hold':None,
}


def components(pred,truth,origin,D):
    r=pred-truth
    total=np.mean(r*r)
    if D is None:
        return np.array([total]),0.
    q=truth-origin
    # The nearest attainable readout is origin + (q @ D) @ D.T, available only at evaluation.
    off=q-(q@D)@D.T
    z=pred-origin
    np.testing.assert_allclose(z,(z@D)@D.T,rtol=1e-8,atol=1e-8)
    floor=np.mean(off**2)
    within=np.sum((r@D)**2)/len(q)
    err=abs(total-floor-within)
    np.testing.assert_allclose(total,floor+within,rtol=1e-8,atol=1e-9)
    return np.array([total,floor,within]),float(err)


def describe(v):
    names=('mse','outside','within')
    return {k:float(x) for k,x in zip(names,v)}


def panel(root):
    principal=json.loads((root/'summary.json').read_text())
    records={name:{'W4':{},'W3_to_W4':{}} for name in METHODS}
    units=[];orth_error=0.;pair_error=0.
    for number in (1,2,3):
        path=root/f'source0_rep{number}.npz'
        with np.load(path,allow_pickle=False) as f:
            assert f['test_number']==number and number not in f['calibration_numbers']
            assert tuple(f['phase_labels'])==('acute','W1','C2','I2','C3','I3')
            assert 'truth_I4' in f and ('truth_C4' in f)==(number in (1,2))
            mu=f['train_means'][1];gate=bool(f['gate_on'])
            units.append(dict(number=number,genes=len(mu),gate_open=gate,observed_arms='CI' if number<=2 else 'I'))
            for method,basis in METHODS.items():
                if basis=='gate':basis='secant3' if gate else 'early3'
                D=None if basis is None else f[basis+'_D']
                if D is not None:
                    assert D.shape==(len(mu),3);np.testing.assert_allclose(D.T@D,np.eye(3),rtol=1e-8,atol=1e-8)
                for kind in ('W4','W3_to_W4'):
                    delta=kind=='W3_to_W4';origin=0. if delta else mu
                    scores={};pred={};truth={}
                    for a in units[-1]['observed_arms']:
                        pred[a]=f[method+'_'+a+'4'];truth[a]=f['truth_'+a+'4']
                        if delta:
                            pred[a]=pred[a]-f[method+'_'+a+'3'];truth[a]=truth[a]-f['truth_'+a+'3']
                        scores[a],err=components(pred[a],truth[a],origin,D);orth_error=max(orth_error,err)
                    scores['observed_arm_average']=np.mean([scores[a] for a in pred],axis=0)
                    if len(pred)==2:
                        scores['average_expression'],err=components((pred['C']+pred['I'])/2,(truth['C']+truth['I'])/2,origin,D)
                        orth_error=max(orth_error,err)
                        scores['contrast_C_minus_I'],err=components(pred['C']-pred['I'],truth['C']-truth['I'],0.,D)
                        orth_error=max(orth_error,err)
                        residual=scores['observed_arm_average']-scores['average_expression']-.25*scores['contrast_C_minus_I']
                        pair_error=max(pair_error,float(np.abs(residual).max()));np.testing.assert_allclose(residual,0.,atol=1e-9)
                    records[method][kind][number]=scores
    results={}
    for name,both in records.items():
        result={};results[name]=result
        for kind,per in both.items():
            matched={k:np.mean([per[r][k] for r in (1,2)],axis=0) for k in per[1]}
            all_numbers=np.mean([per[r]['observed_arm_average'] for r in (1,2,3)],axis=0)
            metric='endpoint' if kind=='W4' else 'change_from_previous'
            existing=principal['fold0_W4'][name][metric]
            np.testing.assert_allclose(all_numbers[0],existing**2,rtol=2e-8,atol=1e-9)
            if kind=='W4':
                np.testing.assert_allclose(matched['contrast_C_minus_I'][0],principal['fold0_W4'][name]['branch']**2,
                                           rtol=2e-8,atol=1e-9)
            result[kind]=dict(paired_numbers_1_2={k:describe(v) for k,v in matched.items()},
                              I_only_number_3=describe(per[3]['I']),published_all_available=describe(all_numbers))
    return dict(units=units,summary_sha256=sha256((root/'summary.json').read_bytes()).hexdigest(),
                max_orthogonal_identity_error=orth_error,max_two_arm_identity_error=pair_error,methods=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('narrow','broad','out'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    result=dict(unit='Mean squared log1p(CPM) error per gene. First compute within numbered sample and arm, then average.',
                identification='Future W4 truth is used only to locate the nearest point in the frozen readout. The outside component is a retrospective lower bound conditional on the fitted decoder. Within includes forecast and coefficient errors.',
                paired='Numbers 1 and 2 have both arms. Half the sum of C and I MSE equals mean-expression MSE plus one quarter of contrast MSE. The equality also holds separately outside and within the subspace.',
                coverage='Number 3 has only I4. Published all-available weights numbers 1, 2, 3 equally after averaging available arms within number. Broad gene eligibility may change by calibration split. Number labels are unpaired across times at culture level.',
                narrow=panel(args.narrow),broad=panel(args.broad))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
