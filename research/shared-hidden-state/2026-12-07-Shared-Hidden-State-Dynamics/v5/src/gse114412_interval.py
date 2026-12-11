"""Score unobserved two-week gaps after fitting one-week HUES8 transitions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from e04_model import MaskedCellEncoder
from gse114412_external import load_bags
from natural_gpu import Transition


def run(root, checkpoint, axis_path):
    import probe

    with axis_path.open() as stream:
        axis = [row['symbol'] for row in csv.DictReader(stream, delimiter='\t')]
    bags, mask = load_bags(root / 'GSE114412_Stage_6.all.cell_metadata.tsv.gz',
                           root / 'GSE114412_Stage_6.raw_indrops_counts.tsv.gz',
                           axis, np.random.default_rng(20261208))
    batches = sorted({batch for batch, _ in bags})
    assert set(bags) == {(batch, week) for batch in batches for week in range(6)}
    keys = sorted(bags)
    position = {key: i for i, key in enumerate(keys)}
    x = np.stack([bags[key][:32].mean(0) for key in keys])
    reference = np.stack([bags[key][32:].mean(0) for key in keys])
    y = np.stack([bags[key].mean(0) for key in keys])
    device = 'cuda'
    t = lambda v: torch.as_tensor(v, device=device, dtype=torch.float32)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    fields = ('genes', 'width', 'latent', 'depth', 'mode')
    encoder = MaskedCellEncoder(**{key: saved['config'][key] for key in fields}).to(device).eval()
    encoder.load_state_dict(saved['model'])
    with torch.no_grad():
        z = np.stack([encoder.encode(t(bags[key][:32]), torch.as_tensor(mask, device=device))
                      .mean(0).cpu().numpy() for key in keys])

    def windows(batch_ids, gaps):
        first, second = gaps
        return np.array([[position[batch, start + offset] for offset in (0, first, first + second)]
                         for batch in batch_ids for start in range(6 - first - second)])

    def advance(model, state, week, gap, method):
        if method == 'repeat':
            for offset in range(gap):
                state = model(state, t((week + offset)[:, None] / 5))
            return state
        unit = model(state, t(week[:, None] / 5))
        return state + gap * (unit - state)

    rows = []
    for held in batches:
        train_batches = [batch for batch in batches if batch != held]
        fit = np.array([batch != held for batch, _ in keys])
        weeks = np.array([week for _, week in keys])
        center, scale = z[fit].mean(0), z[fit].std(0).clip(min=1e-4)
        states = t((z - center) / scale)
        train_windows = windows(train_batches, (1, 1))
        source, middle, end = train_windows.T
        groups = np.array([(str(batch), str(week)) for batch, week in keys])[fit]
        absolute_reader = probe.Ridge(np.c_[np.ones(fit.sum()), states[fit].cpu().numpy()],
                                      y[fit], groups, 100, 1)
        for seed in (7, 17, 29):
            torch.manual_seed(seed)
            model = Transition(states.shape[1], 1).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
            for _ in range(1000):
                opt.zero_grad(set_to_none=True)
                predicted_middle = model(states[source], t(weeks[source, None] / 5))
                predicted_end = model(predicted_middle, t(weeks[middle, None] / 5))
                loss = ((predicted_middle - states[middle]).square() +
                        (predicted_end - states[end]).square()).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
            assert torch.isfinite(loss)
            with torch.no_grad():
                for gaps in ((1, 1), (1, 2), (2, 1), (2, 2)):
                    start, mid, target = windows([held], gaps).T
                    matched = windows(train_batches, gaps)
                    common = np.stack([y[fit & (weeks == weeks[i])].mean(0) for i in target])
                    delta_common = np.stack([
                        (y[matched[weeks[matched[:, 2]] == weeks[i], 2]] -
                         reference[matched[weeks[matched[:, 2]] == weeks[i], 1]]).mean(0)
                        for i in target])
                    endpoints, displacements = {}, {}
                    for method in ('repeat', 'scale'):
                        m = advance(model, states[start], weeks[start], gaps[0], method)
                        final = advance(model, m, weeks[mid], gaps[1], method)
                        endpoints[method] = absolute_reader(np.c_[np.ones(len(target)), final.cpu().numpy()])
                        decoded_middle = absolute_reader(np.c_[np.ones(len(mid)), m.cpu().numpy()])
                        displacements[method] = endpoints[method] - decoded_middle
                    endpoints.update(persistence=x[start], common=common)
                    displacements.update(persistence=np.zeros_like(delta_common), common=delta_common)
                    for task, measured, estimates in (
                        ('absolute', y[target], endpoints),
                        ('disjoint_delta', y[target] - reference[mid], displacements),
                    ):
                        losses = {k: float(np.square(value[:, mask] - measured[:, mask]).mean())
                                  for k, value in estimates.items()}
                        assert all(np.isfinite(value) for value in losses.values())
                        rows.append(dict(batch=held, seed=seed, gaps_weeks=gaps, task=task,
                                         windows=len(target), mse=losses))
    return dict(batches=batches, fit_gaps_weeks=[1, 1], measured_genes=int(mask.sum()), metrics=rows)


if __name__ == '__main__':
    root, checkpoint, axis, probe_dir, output = map(Path, sys.argv[1:])
    sys.path.insert(0, str(probe_dir))
    output.write_text(json.dumps(run(root, checkpoint, axis), indent=2) + '\n')
