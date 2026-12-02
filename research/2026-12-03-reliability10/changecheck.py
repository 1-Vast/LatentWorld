"""Same-donor excess independent-replicate change agreement within culture/stage."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def dot_excess(left, right, donor):
    matrix = left @ right.T / left.shape[1]
    same = np.diag(matrix)
    other = np.asarray(donor)[:, None] != np.asarray(donor)[None, :]
    if not other.any():
        return None
    mismatch = np.array([matrix[i, other[i]].mean() if other[i].any() else np.nan for i in range(len(left))])
    return dict(same=float(same.mean()), mismatch=float(np.nanmean(mismatch)),
                excess=float(np.nanmean(same-mismatch)), per_donor_excess=(same-mismatch).tolist())


def clustered_summary(records, rng, nboot):
    eligible = [r for r in records if r.get('score') is not None]
    if not eligible:
        return {'n_cultures': 0, 'n_windows': 0, 'n_independent_components': 0, 'estimate': None, 'ci95': None}
    cultures = sorted(set(r['culture'] for r in eligible))
    donor_sets = {c: set(d for r in eligible if r['culture'] == c for d in r['donors']) for c in cultures}
    # Build overlap components only from donors ACTUALLY used in this diagnostic.
    components = [{c} for c in cultures]
    changed = True
    while changed:
        changed = False
        for i in range(len(components)):
            for j in range(i):
                a = set.union(*(donor_sets[c] for c in components[i]))
                b = set.union(*(donor_sets[c] for c in components[j]))
                if a & b:
                    components[j] |= components[i]
                    components.pop(i)
                    changed = True
                    break
            if changed:
                break
    # Average windows within culture first; cultures equal weight in point estimate.
    cv = {c: float(np.mean([r['score']['excess'] for r in eligible if r['culture'] == c])) for c in cultures}
    draws = []
    if len(components) >= 2:
        for _ in range(nboot):
            sample = rng.integers(len(components), size=len(components))
            vals = [cv[c] for k in sample for c in components[k]]
            draws.append(np.mean(vals))
    return dict(n_cultures=len(cultures), n_windows=len(eligible),
                n_donor_windows=sum(r['n_eligible'] for r in eligible),
                n_unique_donors=len(set(d for r in eligible for d in r['donors'])),
                n_independent_components=len(components), components=[sorted(c) for c in components],
                estimate=float(np.mean(list(cv.values()))), culture_excess=cv,
                ci95=np.quantile(draws,[.025,.975]).tolist() if draws else None,
                interval_note='Culture-cluster percentile bootstrap, merging cultures sharing actually included donors; no interval when <2 components. Few clusters imply weak interval reliability.')


def analyze(panel, feature_file, cultures, nboot=5000, seed=20261203):
    d = np.load(panel, allow_pickle=False)
    raw = json.loads(Path(feature_file).read_text(encoding='utf-8'))
    features = raw if isinstance(raw,list) else raw.get('features', raw.get('genes_in_prior_order'))
    if features is None or len(features) != 64 or len(set(features)) != 64:
        raise ValueError('Need exactly 64 frozen genes in features or genes_in_prior_order')
    lookup = {g:i for i,g in enumerate(d['genes'].astype(str))}
    cols = [lookup[g] for g in features]
    rep = d['rep'][...,cols].astype(float)
    available = np.isfinite(rep).all(axis=-1)
    if np.any(np.isfinite(rep).any(axis=-1) != available):
        raise ValueError('Partially missing gene profile')
    # This special agreement diagnostic normalizes each physical plate separately.
    mu = rep.mean(axis=-1, keepdims=True)
    sd = rep.std(axis=-1, keepdims=True)
    if np.any(sd[...,0][available] <= 0):
        raise ValueError('Constant observed plate')
    rep = (rep-mu)/sd
    cids, donors = d['culture_ids'].astype(str), d['donor_ids'].astype(str)
    ids, times, plates = d['ids'].astype(str), d['times'].tolist(), d['plate_ids'].astype(str)
    rows = []
    for culture in cultures:
        where = np.flatnonzero(cids == culture)
        for s in range(len(times)-2):
            base = dict(culture=culture, start_h=times[s], middle_h=times[s+1], future_h=times[s+2], n_recorded_donors=len(where))
            mid_two = [i for i in where if available[i,s+1].sum() == 2 and len(set(plates[i,s+1][available[i,s+1]])) == 2]
            both_two = [i for i in mid_two if available[i,s].sum() == 2 and len(set(plates[i,s][available[i,s]])) == 2
                        and not set(plates[i,s]) & set(plates[i,s+1])]
            for kind, selected in [('independent_change',both_two), ('middle_only_all',mid_two), ('middle_only_no_double_baseline',[i for i in mid_two if i not in both_two])]:
                rec = dict(base, kind=kind, n_eligible=len(selected), ids=ids[selected].tolist(), donors=donors[selected].tolist(),
                           n_missing_middle_double=len(where)-len(mid_two), n_middle_double_without_start_double=len(mid_two)-len(both_two))
                rec['n_selected_with_observed_future'] = sum(bool(available[i,s+2].any()) for i in selected)
                if len(set(donors[selected])) != len(selected):
                    raise ValueError('Multiple rows of same donor in one culture/stage')
                rec['plate_ids'] = [{'id':ids[i], 'start':plates[i,s].tolist(), 'middle':plates[i,s+1].tolist()} for i in selected]
                rec['score'] = None
                if len(selected) >= 2:
                    m = rep[selected,s+1]
                    if kind == 'independent_change':
                        b = rep[selected,s]
                        # Two baseline assignments; every product uses disjoint endpoint plates.
                        first = dot_excess(m[:,0]-b[:,0],m[:,1]-b[:,1],donors[selected])
                        second = dot_excess(m[:,0]-b[:,1],m[:,1]-b[:,0],donors[selected])
                        rec['pairing_scores'] = [first,second]
                        rec['score'] = {key:float(np.mean([first[key],second[key]])) for key in ['same','mismatch','excess']}
                        rec['score']['per_donor_excess'] = np.mean([first['per_donor_excess'],second['per_donor_excess']],axis=0).tolist()
                    else:
                        rec['score'] = dot_excess(m[:,0],m[:,1],donors[selected])
                else:
                    rec['gap'] = 'Need >=2 eligible distinct donors within identical culture/start stage for a mismatch comparator'
                rows.append(rec)
    rng = np.random.default_rng(seed)
    summaries = {}
    for kind in ['independent_change','middle_only_all','middle_only_no_double_baseline']:
        selected = [r for r in rows if r['kind']==kind]
        summaries[kind] = clustered_summary(selected,rng,nboot)
        summaries[kind]['by_start_stage'] = {str(t):clustered_summary([r for r in selected if r['start_h']==t],rng,nboot) for t in times[:-2]}
    return dict(input=str(panel),input_sha256=hashlib.sha256(Path(panel).read_bytes()).hexdigest(),feature_file=str(feature_file),
                features=features,feature_sha256=hashlib.sha256(Path(feature_file).read_bytes()).hexdigest(),cultures=cultures,
                normalization='Each plate separately across 64 fixed genes: own mean/population std. No shared per-time x reference.',
                statistic='Average of two disjoint baseline assignments; per-gene dot product same donor minus within-culture/same-stage other-donor mismatches. Positive excess controls common stage direction, not all possible donor-correlated artifacts.',
                future_requirement='This is start-to-middle repeat agreement, not forecasting; future presence is reported but not required.',
                bootstrap=dict(seed=seed,draws=nboot,unit='culture, merged if included donors overlap'),summaries=summaries,records=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cultures',nargs='+',default=['expt_21','expt_34','expt_37'])
    p.add_argument('--bootstrap',type=int,default=5000)
    a=p.parse_args()
    result=analyze(a.input,a.features,a.cultures,a.bootstrap)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result['summaries'],indent=2))


if __name__=='__main__':main()
