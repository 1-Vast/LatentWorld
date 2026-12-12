"""Frozen legacy controls, fixed before evaluating the new studies."""
import json
from pathlib import Path

import numpy as np
import torch

from calibrate import calibrated_step
from controls import alternatives
from eval_retention import trial
from eval_spectral import candidate
from evaluate_bound import bounded_step
from evaluate_context import context_step
from fit_bounded import read
from fit_conditional import read as read_g
from forecast import context,net_coefficients,propagate,exchange
from forecast_g import predict
from training import read_models


def reference_controls():
    diagonal = read_models()
    stable = read()
    lock = json.loads(Path('evidence/spectral.json').read_text())['lock']
    no_blood = {'curriculum':read_g('blood','curriculum')}

    @torch.no_grad()
    def compare(p,cfg,te,mu):
        cols = cfg['cols']
        sets = [np.asarray(t) for t in cfg['supports']]
        m,f,pooled,local = context(p,cols,sets)
        np.testing.assert_allclose(m,mu,atol=1.e-12)
        x = p.x[te,cols[0]]-mu[0]
        obs = p.x[te,cols[1]]-mu[1]
        swap = lambda u: exchange(u,np.zeros(len(te)),p.who[te])
        a = net_coefficients({'memory':diagonal['memory']},f)['memory']
        out = dict(stage=np.zeros_like(x),persist=x,pooled=x*np.prod(pooled),
                   shrink=x*np.prod(.75*pooled[:,None]+.25*local,0),
                   A=np.mean([propagate(x,g,c)[-1][0] for g,c in a],0))
        b = context_step(p,cfg,x,obs,f,diagonal,swap)[0]
        out['B'] = b['memory']
        for key in ['feature_direct','first_only','folded','wrong_pairs']:
            if key in b:
                out['B_'+key] = b[key]
        out['C'] = bounded_step(p,cfg,x,obs,f,stable,swap)[0]['memory']
        out['D'] = calibrated_step(p,cfg,x,obs,f,diagonal,swap)[0]['memory']
        e = trial(p,cfg,te,diagonal)[0]
        out.update(E=e['memory'],minimum=e['minimum'],product=e['product'],single=e['single'])
        spec = candidate(p,cfg,te,lock)[0]
        out.update(F=spec['memory'],F_half=spec['half'])
        out['no_blood'] = predict(p,cfg,te,no_blood)[0]['memory']
        if all(np.array_equal(t,sets[0]) for t in sets):
            tr = sets[0]
            extra,keys = alternatives(p.x[tr][:,cols]-mu,p.block[tr],x,obs if len(sets)==2 else None)
            cfg['tuned'] = dict(zip(('path','direct'),keys))
            out.update(extra)
        return out
    return compare
