"""Link the genuinely pretreatment WM989 clone-frequency measurement to RNA branches."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import zlib

import numpy as np


SPIKES = {'Lin413102', 'Lin236236', 'Lin196617', 'Lin305777', 'Lin312030', 'Lin390707'}
TOTAL = 6000859


def fetch(file_id, interval=None):
    import requests

    headers = {'Accept-Encoding': 'identity'}
    if interval:
        headers['Range'] = f'bytes={interval[0]}-{interval[1]}'
    for trial in range(5):
        try:
            with requests.get(f'https://ndownloader.figshare.com/files/{file_id}', headers=headers,
                              params={'fresh': time.time_ns()}, timeout=(15, 150), stream=True) as r:
                r.raise_for_status()
                if interval and (r.status_code != 206 or not r.headers.get('Content-Range', '').startswith(
                        f'bytes {interval[0]}-{interval[1]}/')):
                    raise ValueError('server did not honor the exact byte range')
                data = r.content
            if not interval or len(data) == interval[1] - interval[0] + 1:
                return data
            raise ValueError('short range response')
        except (ValueError, requests.RequestException):
            if trial == 4:
                raise
            time.sleep(2**trial)


def build_baseline(args):
    import pandas as pd

    index = json.loads(args.index.read_text())
    rows = [r for r in index['entries'] if r['group'] == 'FirstSample']
    assert index['dataset'] == 25024466 and index['zip'] == 44157638 and len(rows) == 19
    args.out.mkdir(parents=True, exist_ok=True)
    reference = args.out / 'FeatureReference_filtered.csv'
    if not reference.exists():
        raw = fetch(44157530)
        assert hashlib.md5(raw).hexdigest() == '53baf971538746f6240dc906c750fff5'
        reference.write_bytes(raw)
    assert hashlib.md5(reference.read_bytes()).hexdigest() == '53baf971538746f6240dc906c750fff5'
    ref = pd.read_csv(reference, usecols=['name', 'sequence'])
    assert ref['name'].is_unique and ref['sequence'].is_unique
    names = ref['name'].to_numpy().astype(str)
    lookup = pd.Index(ref['sequence'])
    total = np.zeros(len(ref), dtype=np.int64)
    for row in rows:
        cache = args.out / (row['name'] + '.deflate')
        if cache.exists():
            packed = cache.read_bytes()
        else:
            start = row['offset']
            data = fetch(44157638, (start, start + row['compressed'] + 640))
            assert data[:4] == b'PK\x03\x04' and struct.unpack_from('<H', data, 8)[0] == 8
            nf, nx = struct.unpack_from('<HH', data, 26)
            assert Path(data[30:30+nf].decode()).name == row['name']
            pos = 30 + nf + nx
            packed = data[pos:pos+row['compressed']]
        payload = zlib.decompress(packed, -15)
        assert len(payload) == row['size'] and zlib.crc32(payload) == row['crc']
        if not cache.exists():
            cache.write_bytes(packed)
        for tab in pd.read_csv(io.BytesIO(payload), sep='\t', header=None,
                               names=['barcode', 'reads'], chunksize=100000):
            obs = tab[tab.reads > 0]
            idx = lookup.get_indexer(obs.barcode.str[16:])
            np.add.at(total, idx[idx >= 0], obs.reads.to_numpy()[idx >= 0])
        print(row['name'], 'CRC verified', flush=True)
    keep = (total > 0) & ~np.isin(names, sorted(SPIKES))
    assert total[keep].sum() == TOTAL and keep.sum() == 65010 and (total[keep] >= 2).sum() == 58994
    np.savez_compressed(args.out / 'first.npz', genes=names[keep], labels=np.array(['FirstSample']),
                        reads=total[keep][None, :])
    receipt = dict(article=25024466, reference_file=44157530, zip_file=44157638,
                   baseline_reads=TOTAL, baseline_positive=int(keep.sum()), members=rows)
    (args.out / 'source.json').write_text(json.dumps(receipt, indent=2))


def initial_counts(path):
    with np.load(path, allow_pickle=False) as data:
        idx, = np.flatnonzero(data['labels'] == 'FirstSample')
        reads = data['reads'][idx]
        names = data['genes'].astype(str)
    assert len(names) == len(set(names)) and len(reads) == len(names)
    assert not (set(names) & SPIKES) and np.issubdtype(reads.dtype, np.integer) and (reads >= 0).all()
    assert reads.sum() == TOTAL and (reads > 0).sum() == 65010 and (reads >= 2).sum() == 58994
    return dict(zip(names[reads > 0], reads[reads > 0]))


def value(fold, key, x):
    return fold[key+'_y'] + (x-fold[key+'_x']) / fold[key+'_scale'] @ fold[key+'_coef']


def evaluate(args):
    import pandas as pd
    from scipy import sparse
    import run_wm as wm

    args.out.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.wm / 'summary.json').read_text())
    for key in ('groups', 'counts', 'genes', 'routes'):
        assert wm.fingerprint(getattr(args, key)) == source['sha256'][key], key
    routes = json.loads(args.routes.read_text())
    with np.load(args.wm / 'units.npz', allow_pickle=False) as unit:
        lib, clone, fold_ids = (unit[k] for k in ('library', 'clone', 'fold'))
    reads = initial_counts(args.gdna)
    raw = np.array([reads.get(c, 0) for c in clone], dtype=np.int64)
    # No assigned pretreatment reads is a censoring category, never a measured zero cell mass.
    seen = raw > 0
    total = sparse.load_npz(args.counts).tocsr().astype(float)
    total = (sparse.diags(1e4 / np.asarray(total.sum(1)).ravel()) @ total).tocsr()
    total.data = np.log1p(total.data)
    losses = []
    def score(f, metric, ctx, method, rows, pred, truth):
        ok = np.isfinite(pred).all(1)
        for r, err in zip(rows[ok], np.mean((pred[ok]-truth[ok])**2, axis=1)):
            losses.append((f, metric, ctx, method, clone[r], int(raw[r]), float(err)))

    for f in range(5):
        with np.load(args.wm / f'fold_{f}.npz', allow_pickle=False) as fold:
            train, test, donor = (fold[k] for k in ('train_source', 'test_source', 'donor'))
            assert (fold_ids[train] != f).all() and (fold_ids[test] == f).all()
            assert set(clone[train]).isdisjoint(clone[test])
            order = fold['abundance_order']
            rna = total[:, order].toarray()
            A, B, G = rna[:, :16:2], rna[:, 1:16:2], rna[:, 16:]
            P = fold['branch_basis']
            prefix = {p: fold['prefix_mean_'+p] for p in routes}
            w = wm.unit_weights(clone[train])
            # Each training clone contributes equally to the pretreatment imputation value.
            tr_unique = np.unique(clone[train])
            detected = [reads[c] for c in tr_unique if c in reads]
            if not detected:
                raise ValueError('No RNA training clones have a measured pretreatment barcode in this fold')
            logged = np.full(len(raw), np.mean(np.log1p(1e6*np.array(detected)/TOTAL)))
            logged[seen] = np.log1p(1e6*raw[seen]/TOTAL)
            features = np.column_stack((logged, seen.astype(float)))
            # A prefix-specific intercept and one shared slope map the two pretreatment features to week 4.
            # Center both inside each training prefix. This cancels differences in each arm's recovered set.
            centers = {p: features[train[lib[train] == p]].mean(0) for p in prefix}
            def centered(rows):
                return features[rows] - np.array([centers[p] for p in lib[rows]])
            def means(rows):
                return np.array([prefix[p] for p in lib[rows]])
            saved = dict(fold=np.array(f), train_source=train, test_source=test, donor=donor,
                         abundance_order=order, target_genes=fold['genes_target'],
                         train_clone=clone[train], test_clone=clone[test], reads=raw[test],
                         baseline_train_features=features[train], baseline_test_features=features[test],
                         train_detected_log_cpm_mean=np.mean(np.log1p(1e6*np.array(detected)/TOTAL)),
                         frozen_fold_sha256=wm.fingerprint(args.wm/f'fold_{f}.npz'))
            saved.update({'baseline_center_'+p:v for p,v in centers.items()})
            predict = wm.fit(centered(train), rna[train]-means(train), w, saved, 'baseline_cut', False)
            delta = predict(centered(test))
            anchor = means(test)
            swap = np.full_like(delta, np.nan)
            ok = donor >= 0
            assert (lib[test[ok]] == lib[donor[ok]]).all() and (clone[test[ok]] != clone[donor[ok]]).all()
            assert (fold_ids[donor[ok]] == f).all()
            if ok.any():
                swap[ok] = predict(centered(donor[ok]))
            states = {}
            def add_state(name, d, panels):
                z = (anchor[:,16:]+d[:,16:]) @ P
                if panels:
                    ia = A[test]-anchor[:,:16:2]-d[:,:16:2]
                    z += value(fold, 'branch_gain_A', ia)
                    if panels == 2:
                        ib = B[test]-anchor[:,1:16:2]-d[:,1:16:2]-value(fold, 'B_given_A', ia)
                        z += value(fold, 'branch_gain_B', ib)
                cut = anchor[:,16:] + (z-anchor[:,16:]@P)@P.T
                states[name] = (z, cut)
                saved[name+'_cut_z'] = z
                saved[name+'_cut_rna'] = cut
            for allowed, name in enumerate(('0','A','AB')):
                add_state('prefix_'+name, np.zeros_like(delta), allowed)
                np.testing.assert_allclose(states['prefix_'+name][0], fold['branch_'+name+'_cut_z'], atol=1e-9)
                add_state('gdna_'+name, delta, allowed)
            add_state('swap_gdna_0', swap, 0)
            add_state('swap_gdna_AB', swap, 2)
            saved['week4_proposal'] = delta
            for name, (_, cut) in states.items():
                for p in prefix:
                    keep = lib[test] == p
                    score(f, 'midpoint', p, name, test[keep], cut[keep], G[test[keep]])
            pos = {int(s): i for i,s in enumerate(test)}
            estimates = {}
            # Native direct controls learn route-specific effects from exactly the same information.
            direct = {'direct_gdna':features, 'direct_gdna_A':np.column_stack((features,A)),
                      'direct_gdna_AB':np.column_stack((features,rna[:,:16]))}
            for p, variants in routes.items():
                for r in variants:
                    if r+'_test_rows' not in fold:
                        continue
                    s, e = fold[r+'_test_rows'].T
                    st, et = fold[r+'_train_rows'].T
                    assert (fold_ids[et] != f).all() and (fold_ids[e] == f).all()
                    ix = np.array([pos[int(k)] for k in s], int)
                    pred = {}
                    rho = fold['branch_rho_'+r.split('to')[1]]
                    shift = fold['branch_'+r+'_shift']
                    yr = fold['branch_'+r+'_target_rna']
                    zr = fold['branch_'+r+'_target_z']
                    for name, (z, cut) in states.items():
                        half = wm.advance(z[ix], rho, shift, 14.)
                        end = wm.advance(half, rho, shift, 14.)
                        np.testing.assert_allclose(end, rho*z[ix]+shift, equal_nan=True, atol=1e-9)
                        hat = yr+(end-zr)@P.T
                        saved[r+'_'+name+'_day14_z'] = half
                        saved[r+'_'+name+'_end_z'] = end
                        pred[name] = (hat,hat-cut[ix])
                    for name, old in [('common','common'),('direct_A','direct_A'),('direct_AB','direct_AB')]:
                        pred[name] = (fold[r+'_'+old+'_endpoint'],fold[r+'_'+old+'_change'])
                    truth, change = G[e], G[e]-G[s]
                    for name, x in direct.items():
                        fit = wm.fit(x[st],np.column_stack((G[et],G[et]-G[st])),np.ones(len(st)),saved,r+'_'+name)
                        pred[name] = np.hsplit(fit(x[s]),2)
                    saved[r+'_source_endpoint'] = np.column_stack((s,e))
                    saved[r+'_truth'] = truth
                    saved[r+'_true_change'] = change
                    for name,(hat,dhat) in pred.items():
                        saved[r+'_'+name+'_endpoint'] = hat
                        saved[r+'_'+name+'_change'] = dhat
                        score(f,'endpoint',r,name,s,hat,truth)
                        score(f,'change',r,name,s,dhat,change)
                    estimates[r] = ({int(i):j for j,i in enumerate(s)},pred)
            for key in (k[:-12] for k in fold.files if k.endswith('_paired_test')):
                tr, te = fold[key+'_paired_train'], fold[key+'_paired_test']
                if len(tr)<2 or not len(te):
                    continue
                a,b = key.split('__')
                s, ea, eb = te.T
                st, ta, tb = tr.T
                truth = G[ea]-G[eb]
                pred = {'paired_common':np.broadcast_to((G[ta]-G[tb]).mean(0),truth.shape),
                        'zero_contrast':np.zeros_like(truth)}
                for name,x in direct.items():
                    fit = wm.fit(x[st],G[ta]-G[tb],np.ones(len(st)),saved,key+'_paired_'+name)
                    pred['paired_'+name] = fit(x[s])
                for name in estimates[a][1]:
                    def endpoint(r):
                        index,values = estimates[r]
                        return values[name][0][[index[int(i)] for i in s]]
                    pred[name] = endpoint(a)-endpoint(b)
                saved[key+'_paired_test'] = te
                saved[key+'_truth'] = truth
                for name,v in pred.items():
                    saved[key+'_'+name+'_branch'] = v
                    score(f,'branch',key,name,s,v,truth)
                    for j in range(len(s)):
                        valid = (np.arange(len(s))!=j) & np.isfinite(v).all(1)
                        if valid.any() and np.isfinite(v[j]).all():
                            error = np.mean(((v[j]-v[valid])-(truth[j]-truth[valid]))**2)
                            losses.append((f,'clone_by_branch',key,name,clone[s[j]],int(raw[s[j]]),float(error)))
            np.savez_compressed(args.out/f'fold_{f}.npz',**saved)
    frame = pd.DataFrame(losses,columns=['fold','metric','route','method','clone','reads','mse'])
    frame.to_csv(args.out/'unit_losses.csv',index=False)
    report = dict(baseline_source='Figshare 25024466, pretreatment FirstSample only, 19 technical libraries pooled',
                  denominator='Retrospective RNA archive followed by per-node n>=2 and available measured endpoints; one pooled biological tree.',
                  scales='RNA log1p(CP10k) per clone/library; pretreatment log1p(barcode reads per million), separate detected indicator.',
                  field='Frozen branch field and observation gains from run_wm. Baseline-to-day28 is a trained conditional point estimate; day14 within the suffix is unmeasured.',
                  unique_baseline_in_archive={c:sum(1 for cl in set(clone) if reads.get(cl,0)>=c) for c in (1,2)},
                  archival_clones=len(set(clone)), gdna_sha256=wm.fingerprint(args.gdna),
                  wm_summary_sha256=wm.fingerprint(args.wm/'summary.json'), scores={}, matched={})
    def summarize(group):
        unit = group.groupby(['route','clone']).mse.mean()
        return dict(equal_clone_rmse=float(np.sqrt(unit.groupby('clone').mean().mean())),
                    equal_route_rmse=float(np.sqrt(unit.groupby('route').mean().mean())),
                    clones=int(group.clone.nunique()), clone_routes=len(unit),
                    baseline_detected_clones=int(group.loc[group.reads>0,'clone'].nunique()),
                    by_route_rmse={k:float(np.sqrt(v)) for k,v in unit.groupby('route').mean().items()})
    for (metric,method), group in frame.groupby(['metric','method']):
        report['scores'].setdefault(metric,{})[method] = summarize(group)
    for metric, group in frame.groupby('metric'):
        for budget in ('0','AB'):
            compare=['prefix_'+budget,'gdna_'+budget,'swap_gdna_'+budget]
            if metric!='midpoint':
                compare.append('direct_gdna' if budget=='0' else 'direct_gdna_AB')
            both=group[group.method.isin(compare)].pivot_table(index=['fold','route','clone'],columns='method',values='mse')
            if not set(compare)<=set(both):
                continue
            shared=both[compare].dropna().index
            # The double-difference uses within-fold clone pairs. Finite swaps require other
            # held clones in that same prefix, hence the entire group shares swap availability.
            common=group.set_index(['fold','route','clone']).loc[shared].reset_index()
            report['matched'].setdefault(metric,{})[budget]={m:summarize(common[common.method==m]) for m in compare} if len(common) else {}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='command', required=True)
    prepare = cmd.add_parser('prepare', help='download only the 19 pretreatment counts and feature reference')
    prepare.add_argument('--index', required=True, type=Path)
    prepare.add_argument('--out', required=True, type=Path)
    run = cmd.add_parser('run', help='evaluate pretreatment gDNA and measured midpoint RNA')
    for arg in ['gdna', 'groups', 'counts', 'genes', 'routes', 'wm', 'out']:
        run.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        build_baseline(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
