"""Allow the state of every measured program to drive each edited receiver."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import molecular as m


def predict(d, U, gates, train, test, tau, ridge):
    mid, end = d[3:5]
    K, Q, _ = m.kernel(d, train, test)
    observed = mid[train]
    scale = max(1e-12, np.square(observed).sum(1).mean())
    h1, h2 = 1 - np.exp(-np.array([24.,48.])/tau)
    h = np.repeat([h1,h2],len(train))
    joint = np.block([[K,K],[K,K+observed@observed.T/scale]]) * np.outer(h,h)
    factor = cho_factor(joint + ridge*np.eye(len(joint)))
    target = np.concatenate([observed,end[train]-(1-h2)*observed])
    solved = cho_solve(factor,target)
    observed_program = observed@U
    target_program = solved@U
    for key, gate in gates.items():
        # Unseen receivers have a ridge-optimal coefficient of zero.
        receivers = np.flatnonzero(gate[train].any(0))
        basis = U[:,receivers]
        B2 = (gate[train][:,receivers,None]*observed_program[:,None,:]).reshape(len(train),-1)
        B = np.concatenate([np.zeros_like(B2),h2*B2])
        invB = cho_solve(factor,B)
        width = U.shape[1]
        gram = np.kron(basis.T@basis,np.ones((width,width)))
        H = (B.T@invB)*gram + ridge*np.eye(B.shape[1])
        rhs = (B.reshape(len(B),len(receivers),width)*target_program[:,receivers,None]).sum(0)
        beta = cho_solve(cho_factor(H),rhs.ravel()).reshape(len(receivers),width)
        correction = (invB.reshape(len(B),len(receivers),width)*beta).sum(2)@basis.T
        w = (h[:,None]*(solved-correction)).reshape(2,len(train),-1)
        base = Q@w.sum(0)
        state = h1*base
        shared = (state@observed.T/scale)@w[1]
        edit = ((state@U@beta.T)*gate[test][:,receivers])@basis.T
        yield key,(1-h2)*state+h2*(base+shared+edit)


def run():
    d,U,gate,_ = m.programs()
    gates = m.cases(gate)
    # The no-edit result is common to both parametrizations and already archived.
    del gates["none"]
    y,drug = d[4:6]
    archive, scores, selected = {},{k:{} for k in gates},[]
    for fold,(train,test) in enumerate(m.previous.folds(drug)):
        losses = {k:[] for k in gates}
        for tau,ridge in m.CONFIGS:
            errors = {k:[] for k in gates}
            for a,b in m.previous.folds(drug[train]):
                for k,z in predict(d,U,gates,train[a],train[b],tau,ridge):
                    errors[k].extend(m.unit_errors(y[train[b]],z,drug[train[b]]).values())
            for k in gates:
                losses[k].append(np.mean(errors[k]))
        preferred = {k:m.CONFIGS[np.argmin(v)] for k,v in losses.items()}
        selected.append(preferred)
        for config in set(preferred.values()):
            subset = {k:v for k,v in gates.items() if preferred[k]==config}
            for k,z in predict(d,U,subset,train,test,*config):
                archive[f"{fold}/{k}"] = z
                scores[k].update(m.unit_errors(y[test],z,drug[test]))
        print(f"finished fold {fold}",flush=True)
    np.savez_compressed("directed-predictions.npz",**archive)
    report = dict(scores={k:np.mean(list(v.values())) for k,v in scores.items()},
                  per_drug=scores,configs=selected)
    Path("directed.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
