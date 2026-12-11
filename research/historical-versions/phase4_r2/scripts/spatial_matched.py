"""Evaluate degree-preserving and expression-composition-matched spatial controls."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import sklearn
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
import torch

from audit_data import column
from spatial_structured import Readout


def read_data(path):
    with h5py.File(path) as f:
        obs, mat = f['obs'], f['X']
        section, donor, x, y = (column(obs[k]) for k in ('library_key', 'donor_id', 'x', 'y'))
        genes = column(f['var/_index'])
        raw = csr_matrix((mat['data'][:], mat['indices'][:], mat['indptr'][:]),
                         shape=tuple(mat.attrs['shape'])).toarray()
        annotation_counts = {}
        for key in ('cell_type', 'cell_type_ontology_term_id', 'niche', 'region'):
            if key not in obs:
                annotation_counts[key] = None
            else:
                values = np.char.lower(column(obs[key]).astype(str))
                annotation_counts[key] = int((~np.isin(values, ['nan', '<missing>', 'none', ''])).sum())
    coords = np.column_stack((x, y))
    if (len(set(section)) != 3 or len(set(zip(section, donor))) != 3 or
            len(set(genes)) != len(genes) or not np.isfinite(coords).all() or
            not np.isfinite(raw).all() or (raw < 0).any()):
        raise ValueError('Expected three identifiable sections, unique genes and finite coordinates/counts')
    return section, donor, coords, genes, raw, annotation_counts


def split_data(section, coords, n_genes, seed):
    # Match every RNG draw in spatial_structured.py, including the whole-neighborhood shuffle.
    rng = np.random.default_rng(seed)
    hidden = np.sort(rng.choice(n_genes, n_genes // 5, replace=False))
    keep = np.setdiff1d(np.arange(n_genes), hidden)
    refs, centers, actual, shuffled = {}, {}, {}, {}
    for name in sorted(set(section)):
        cells = np.flatnonzero(section == name)
        cells = cells[rng.permutation(len(cells))]
        ref, masked = cells[:len(cells)//2], cells[len(cells)//2:]
        if len(ref) < 8:
            raise ValueError('Each section needs at least eight reference cells')
        near = ref[cKDTree(coords[ref]).query(coords[masked], k=8)[1]]
        refs[name], centers[name], actual[name] = ref, masked, near
        shuffled[name] = near[rng.permutation(len(near))]
    return keep, hidden, refs, centers, actual, shuffled


def rewire(actual, rng, labels=None):
    """Exchange senders between disjoint pairs of receivers, rejecting duplicate edges."""
    graph = actual.copy()
    n, k = graph.shape
    rows = np.arange(n)
    attempted = accepted = 0
    for _ in range(2):
        # Visit every slot of every row once per sweep, in a different order for each row.
        slot_order = rng.random((n, k)).argsort(axis=1)
        for col in slot_order.T:
            order = rng.permutation(n)
            if labels is None:
                buckets = (order,)
            else:
                tags = labels[graph[rows, col]]
                order = order[np.argsort(tags[order], kind='stable')]
                buckets = np.split(order, np.flatnonzero(np.diff(tags[order])) + 1)
            for bucket in buckets:
                left, right = bucket[:2*(len(bucket)//2):2], bucket[1::2]
                u, v = graph[left, col[left]], graph[right, col[right]]
                ok = (graph[left] != v[:, None]).all(1) & (graph[right] != u[:, None]).all(1)
                a, b = left[ok], right[ok]
                graph[a, col[a]], graph[b, col[b]] = v[ok], u[ok]
                attempted += len(left)
                accepted += int(ok.sum())
    return graph, dict(attempted_swaps=attempted, accepted_swaps=accepted)


def fit_proxy(expr, keep, refs, training, seed):
    rows = np.concatenate([refs[s] for s in training])
    x = expr[np.ix_(rows, keep)]
    mean, scale = x.mean(0), x.std(0).clip(min=1e-4)
    labels = np.full(len(expr), -1, dtype=np.int8)
    with threadpool_limits(limits=2):
        km = MiniBatchKMeans(n_clusters=8, n_init=1, batch_size=1024, max_iter=50, random_state=seed)
        km.fit((x - mean) / scale)
        for ids in refs.values():
            labels[ids] = km.predict((expr[np.ix_(ids, keep)] - mean) / scale)
    return labels, dict(n_training_reference_cells=len(rows), training_sections=training,
                        n_visible_genes=len(keep), n_clusters=8, kmeans_steps=int(km.n_steps_),
                        reference_cluster_counts={s: np.bincount(labels[ids], minlength=8).tolist()
                                                  for s, ids in refs.items()})


def audit_graph(graph, actual, refs, centers, coords, labels, composition_matched):
    if (graph.shape != actual.shape or np.intersect1d(refs, centers).size or
            not np.isin(graph, refs).all() or not (np.diff(np.sort(graph, axis=1), axis=1) > 0).all()):
        raise ValueError('Graph violates the within-section, bipartite, unique-neighbor contract')
    degree = np.bincount(graph.ravel(), minlength=len(coords))
    original_degree = np.bincount(actual.ravel(), minlength=len(coords))
    max_difference = int(np.max(np.abs(degree - original_degree)))
    if max_difference or (labels[graph] < 0).any():
        raise ValueError('Sender degrees differ or expression proxy labels are missing')
    hist = np.eye(8, dtype=np.int16)
    change = hist[labels[graph]].sum(1) - hist[labels[actual]].sum(1)
    max_count_difference = int(np.abs(change).max())
    if composition_matched and max_count_difference:
        raise ValueError('Proxy-matched rewiring changed the per-receiver composition')
    retained = (graph[:, :, None] == actual[:, None, :]).any(2)
    distances = np.linalg.norm(coords[graph] - coords[centers, None], axis=2)
    return dict(receiver_degree=graph.shape[1], max_sender_degree_difference=max_difference,
                max_receiver_cluster_count_difference=max_count_difference,
                mean_receiver_composition_tv=float(np.abs(change).sum(1).mean() / (2 * graph.shape[1])),
                retained_original_edge_fraction=float(retained.mean()),
                median_edge_distance=float(np.median(distances)), mean_edge_distance=float(distances.mean()),
                n_receivers=len(graph), n_reference_cells=len(refs), n_edges=int(graph.size))


def fit_readout(expr, coords, keep, hidden, centers, near, n_train, arm, seed, args, target):
    device = torch.device(args.device)
    x = torch.as_tensor(expr[np.ix_(centers, keep)], device=device)
    y = torch.as_tensor(expr[np.ix_(centers, hidden)], device=device)
    torch.manual_seed(seed)
    order = np.random.default_rng(seed + 19)
    model = Readout(len(keep), expr.shape[1], len(hidden)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)

    def predict(rows):
        local = near[rows]
        offsets = coords[local] - coords[centers[rows], None]
        patch = np.concatenate((np.zeros_like(offsets[:, :1]), offsets), axis=1)
        return model(x[rows], torch.as_tensor(expr[local], device=device),
                     torch.as_tensor(patch, dtype=torch.float32, device=device), arm != 'rna_only')

    curve = []
    for step in range(1, args.steps + 1):
        rows = order.integers(n_train, size=128)
        opt.zero_grad(set_to_none=True)
        loss = (predict(rows) - y[rows]).square().mean()
        loss.backward()
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            curve.append(dict(step=step, train_batch_mse=float(loss.detach())))
    model.eval()
    with torch.no_grad():
        errors = [(predict(rows) - y[rows]).flatten().square()
                  for rows in np.array_split(np.arange(n_train, len(centers)), min(32, len(centers)-n_train))]
        rmse = float(torch.cat(errors).mean().sqrt())
    torch.save(model.state_dict(), target)
    return rmse, dict(parameters=sum(p.numel() for p in model.parameters()), curve=curve,
                      checkpoint_sha256=sha256(target.read_bytes()).hexdigest())


def run(args, out):
    section, donor, coords, genes, raw, annotations = read_data(args.data)
    data_sha = sha256(args.data.read_bytes()).hexdigest()
    program_bank = json.loads(args.program_manifest.read_text(encoding='utf-8'))
    panel = set(genes)
    coverage = [dict(id=p['id'], overlap=len(panel.intersection(p['members']))) for p in program_bank['programs']]
    history = {}
    history_steps = None
    if args.prior:
        prior = json.loads(args.prior.read_text(encoding='utf-8'))
        if prior['data_sha256'] != data_sha:
            raise ValueError('Historical structured readout used a different dataset')
        history = {(r['seed'], r['section'], r['arm']): r for r in prior['records']}
        history_steps = prior['steps']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = sorted(set(section.tolist()))
    records, audits, manifests = [], [], []
    for seed in args.seeds:
        keep, hidden, refs, centers, actual, shuffled = split_data(section, coords, len(genes), seed)
        expr = np.log1p(1e3 * raw / raw[:, keep].sum(1, keepdims=True).clip(min=1)).astype('float32')
        degree, degree_counts, arrays = {}, {}, {}
        for i, s in enumerate(names):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 410, i]))
            degree[s], degree_counts[s] = rewire(actual[s], rng)
            for key, value in (('ref', refs[s]), ('center', centers[s]), ('actual', actual[s]),
                               ('shuffled', shuffled[s]), ('degree_rewired', degree[s])):
                arrays[f's{i}_{key}'] = value.astype('int32')
        proxy_fits = []
        for fold, heldout in enumerate(names):
            training = [s for s in names if s != heldout]
            sequence = training + [heldout]
            center_rows = np.concatenate([centers[s] for s in sequence])
            n_train = len(center_rows) - len(centers[heldout])
            labels, fit = fit_proxy(expr, keep, refs, training, seed)
            proxy_fits.append(dict(heldout=heldout, **fit))
            arrays[f'f{fold}_reference_labels'] = labels
            matched = {}
            for i, s in enumerate(names):
                rng = np.random.default_rng(np.random.SeedSequence([seed, 410, i]))
                matched[s], matched_counts = rewire(actual[s], rng, labels)
                arrays[f'f{fold}_s{i}_composition_matched'] = matched[s].astype('int32')
                for arm, graph, counts in (('structured', actual[s], {}), ('shuffled', shuffled[s], {}),
                                           ('degree_rewired', degree[s], degree_counts[s]),
                                           ('composition_matched', matched[s], matched_counts)):
                    audit = audit_graph(graph, actual[s], refs[s], centers[s], coords, labels, arm == 'composition_matched')
                    audits.append(dict(seed=seed, heldout=heldout, section=s, arm=arm, **counts, **audit))
            for arm, graphs in (('rna_only', actual), ('structured', actual), ('shuffled', shuffled),
                                ('degree_rewired', degree), ('composition_matched', matched)):
                previous = history.get((seed, heldout, arm))
                if previous and (previous['hidden_genes'] != genes[hidden].tolist() or
                                 previous['masked_cells'] != len(centers[heldout]) or previous['train_cells'] != n_train):
                    raise ValueError('Historical seed, hidden panel or section split disagrees')
                near = np.concatenate([graphs[s] for s in sequence])
                path = out / f'{seed}_{heldout}_{arm}.pt'
                rmse, receipt = fit_readout(expr, coords, keep, hidden, center_rows, near, n_train, arm, seed, args, path)
                row = dict(seed=seed, section=heldout, donor=str(donor[centers[heldout][0]]), arm=arm,
                           n_train=n_train, n_test=len(centers[heldout]), rmse=rmse,
                           rmse_minus_prior=(rmse - previous['rmse']) if previous and history_steps == args.steps else None)
                print(json.dumps(row), flush=True)
                records.append(dict(**row, **receipt))
        graph_file = out / f'graphs_seed_{seed}.npz'
        np.savez_compressed(graph_file, **arrays)
        manifests.append(dict(seed=seed, hidden_genes=genes[hidden].tolist(), proxy_fits=proxy_fits,
                              graph_file=graph_file.name, graph_sha256=sha256(graph_file.read_bytes()).hexdigest()))
    fields = ['seed', 'section', 'donor', 'arm', 'n_train', 'n_test', 'rmse', 'rmse_minus_prior']
    with (out / 'rows.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    receipt = dict(records=records, graph_audits=audits, mask_manifest=manifests, section_order=names,
                   data_sha256=data_sha, program_manifest_sha256=sha256(args.program_manifest.read_bytes()).hexdigest(),
                   program_bank_coverage=coverage, program_minimum_members=30,
                   n_programs_passing=sum(p['overlap'] >= 30 for p in coverage),
                   annotation_nonmissing_counts=annotations,
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   readout_script_sha256=sha256(Path(__file__).with_name('spatial_structured.py').read_bytes()).hexdigest(),
                   prior_sha256=sha256(args.prior.read_bytes()).hexdigest() if args.prior else None,
                   torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
                   steps=args.steps, batch=128, lr=.001, device=args.device,
                   graph_archive='s and f refer to section_order and held-out section index. Node IDs are source rows. Non-reference proxy labels equal -1.',
                   proxy='Eight MiniBatchKMeans groups, fit on standardized visible genes of training-section reference cells. Held-out reference labels use frozen centroids and training normalizers.',
                   graph_matching='Two full edge-swap sweeps within each section. Both controls preserve each receiver and sender degree. Composition swaps also preserve each receiver proxy histogram.',
                   geometry='Each graph uses actual coordinates of its assigned senders. Edge lengths are measured in source coordinate units. Distance and annotated cell composition are uncontrolled.',
                   scope='Static center-gene prediction with contemporaneously visible reference cells. Section, donor and disease status are linked in these three sections.')
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--program-manifest', type=Path, required=True)
    cli.add_argument('--prior', type=Path, help='Historical spatial_structured receipt for replay comparison')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--steps', type=int, default=500)
    cli.add_argument('--device', default='cuda')
    cli.add_argument('--seeds', type=int, nargs='+', default=[7, 17, 29])
    args = cli.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or args.out.exists():
        cli.error('Steps must be positive, seeds unique, and the output directory new')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix='.spatial-matched-') as tmp:
        out = Path(tmp) / 'result'
        out.mkdir()
        run(args, out)
        out.rename(args.out)
