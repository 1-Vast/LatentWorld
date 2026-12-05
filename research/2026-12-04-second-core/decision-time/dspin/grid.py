"""Fixed-budget interpolation on observed cell-subtype proportions."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import jensenshannon


def simplex(values):
    """Euclidean projection, one composition per row."""
    sorted_values = np.sort(values, axis=-1)[..., ::-1]
    shift = (np.cumsum(sorted_values, axis=-1) - 1) / np.arange(1, values.shape[-1]+1)
    level = np.max(np.where(sorted_values > shift, shift, -np.inf), axis=-1, keepdims=True)
    return np.maximum(values - level, 0)


def cosine(a, b):
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a*b).sum(-1), denominator,
                     out=np.zeros_like(denominator), where=denominator>1e-12)


def score(y, estimate, ctrl):
    return np.column_stack([np.abs(y-estimate).sum(-1) / 2, cosine(y, estimate),
                            jensenshannon(y.T, estimate.T, axis=0) ** 2,
                            cosine(y-ctrl, estimate-ctrl)])


def direct(method, z, y, query):
    settings = ([(width, ridge) for width in (0.2,0.5,1,2) for ridge in (1e-5,.01,.1)]
                if method=="gaussian" else [1e-5,.01,.1])

    def predict(which, new_z, par):
        if method=="thinplate":
            return simplex(RBFInterpolator(z[which], y[which], kernel="thin_plate_spline",
                                           smoothing=par)(new_z))
        width,ridge = par
        def kernel(a,b):
            return np.exp(-np.sum((a[:,None]-b[None,:])**2,-1)/(2*width**2))
        k = kernel(z[which],z[which])
        base = y[which].mean(0)
        return simplex(base+kernel(new_z,z[which]) @
                       np.linalg.solve(k+ridge*np.eye(len(k)),y[which]-base))

    ids = np.arange(len(z))
    def held_score(par):
        preds = np.vstack([predict(ids[ids!=i],z[i:i+1],par) for i in ids])
        return np.mean(np.abs(y-preds).sum(-1)/2)
    best = min(settings,key=held_score)
    return predict(ids,query,best)


def predict(counts, anchors):
    m,n,k = counts.shape
    x,y = np.indices((m,n))
    mask = (x==0)|(y==0)
    for i,j in anchors:
        mask[i,j] = True
    # The outcome arrays are sliced before fitting or any preprocessing.
    edge1 = counts[:,0] / counts[:,0].sum(-1,keepdims=True)
    edge2 = counts[0,:] / counts[0,:].sum(-1,keepdims=True)
    ctrl = edge1[0]
    additive = edge1[:,None] + edge2[None,:] - ctrl
    a_counts,b_counts,c_counts = counts[:,0]+.5,counts[0,:]+.5,counts[0,0]+.5
    log_odds = np.log(a_counts)[:,None]+np.log(b_counts)[None,:]-np.log(c_counts)
    odds = np.exp(log_odds-log_odds.max(-1,keepdims=True))
    predictions = {"additive":simplex(additive),"relative_odds":odds/odds.sum(-1,keepdims=True),
                   "control":np.broadcast_to(ctrl,additive.shape)}
    x=x/(m-1)
    y=y/(n-1)
    coordinates = np.stack([x,y],-1)
    p_train = counts[mask]/counts[mask].sum(-1,keepdims=True)
    for name in ["thinplate","gaussian"]:
        predictions[name] = direct(name,coordinates[mask],p_train,
                                   coordinates.reshape(-1,2)).reshape(m,n,k)

    def responses(edge):
        direction = edge[-1]-ctrl
        return np.clip((edge-ctrl) @ direction / max(direction @ direction,1e-15),0,1)
    geometric = responses(edge1)[:,None]*responses(edge2)[None,:]
    for name,w in [("rank_interaction",x*y),("response_interaction",geometric)]:
        coeff = np.zeros(k)
        if anchors:
            ix = tuple(np.array(anchors).T)
            p = counts[ix]/counts[ix].sum(-1,keepdims=True)
            a = w[ix]
            coeff = a@(p-additive[ix])/max(a@a,1e-15)
        predictions[name]=simplex(additive+w[...,None]*coeff)
    return predictions


def evaluate(tag, counts):
    m,n,k=counts.shape
    assert np.all(counts.sum(-1)>0)
    truth=counts/counts.sum(-1,keepdims=True)
    ctrl=truth[0,0]
    cal=[(m-1,n-1),(2,4),(3,2)]
    ix1,ix2=np.indices((m,n))
    common=(ix1>0)&(ix2>0)
    for point in cal:
        common[point]=False
    untouched=(ix1>0)&(ix2>0)&~np.isin(ix1,[a for a,b in cal])&~np.isin(ix2,[b for a,b in cal])
    result={}
    all_preds={}
    for budget in [0,1,3]:
        anchors=cal[:budget]
        held=(ix1>0)&(ix2>0)
        for point in anchors:
            held[point]=False
        preds=predict(counts,anchors)
        alternative=counts.copy()
        alternative[held]=np.roll(alternative[held],1,axis=-1)
        replay=predict(alternative,anchors)
        result[budget]={"sets":{},"leak_max":max(float(np.abs(p-replay[key]).max())
                                                        for key,p in preds.items())}
        for case,which in [("held",held),("common",common),("untouched",untouched)]:
            result[budget]["sets"][case]={"n":int(which.sum()),"methods":{
                name:list(score(truth[which],p[which],ctrl).mean(0)) for name,p in preds.items()}}
        for name,p in preds.items():
            all_preds[f"b{budget}_{name}"]=p
    np.savez_compressed(f"{tag}-predictions.npz",counts=counts,**all_preds)
    return result


if __name__=="__main__":
    with np.load("counts.npz",allow_pickle=False) as pack:
        result={tag:evaluate(tag,pack[tag]) for tag in pack.files}
    Path("results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
