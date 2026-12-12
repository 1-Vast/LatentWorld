"""CPU resource audit of frozen day-one placement fits. No updates or outcome queries."""
from collections import Counter
from pathlib import Path
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from placement_fit import inputs, read_role, restore, standard, tensors, verify
from placement_forecast import plans, roll
from placement_model import SEEDS, objective, setup
from sources import sha, write


GROUPS = {k: (k,) for k in ('T', 'O', 'S', 'D', 'Dminus', 'Sum', 'cutfit', 'Cal')}
GROUPS.update(F=('O2', 'D2'), DD=('D2', 'D2b'))
REPEATS = 40


class Trace(TorchDispatchMode):
    """Count executed ATen contractions and pointwise readout terms from their shapes."""
    def __init__(self, backward=False):
        super().__init__()
        self.backward = backward
        self.shapes = Counter()
        self.work = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        aten = torch.ops.aten
        if func == aten.bmm.default:
            key, cost = 'bmm_mac', out.numel() * args[0].shape[-1]
        elif func in (aten.tanh.default, aten.tanh_backward.default):
            key, cost = 'tanh_elements', out.numel()
        elif (func == aten.mul.Tensor and out.ndim == 3 and out.shape[-1] in (2, 3, 4, 5)
              and all(isinstance(x, torch.Tensor) and x.ndim == 3 for x in args[:2])):
            # Model.activate multiplies [seed,rows,width] by [seed,1,width].
            # The 10-column objective and its gradients are deliberately excluded.
            key, cost = 'readout_mac', out.numel()
            if self.backward:
                key = 'dh_mul' if any(x.shape[1] == 1 for x in args[:2]) else 'dv_mac'
        else:
            return out
        self.shapes[key + ' ' + ' @ '.join(str(tuple(x.shape)) for x in args[:2])] += 1
        self.work[key] += cost
        return out

    def report(self):
        w = self.work
        dots = w['dv_mac'] if self.backward else w['readout_mac']
        assert dots == w['tanh_elements'] > 0 and w['bmm_mac'] > 0
        if self.backward:
            assert w['dh_mul'] == dots
        mac = w['bmm_mac'] + dots
        return dict(**w, linear_mac=mac, linear_mac_equiv=mac+w['dh_mul'], calls=dict(self.shapes))


def training(net, batch):
    x, c, y, w = batch
    net.train()
    fwd, bwd = Trace(), Trace(True)
    saved, storage = [], {}

    def pack(t):
        saved.append(t.numel()*t.element_size())
        s = t.untyped_storage()
        storage[s.data_ptr()] = s.nbytes()
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with fwd:
            loss = objective(net(x, c), y, w, net.rule == 'omit')
        with bwd:
            loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    net.zero_grad(set_to_none=True)
    net.eval()
    forward, backward = fwd.report(), bwd.report()
    assert forward['linear_mac'] == len(SEEDS)*len(x)*10*net.count
    assert forward['tanh_elements'] == backward['tanh_elements']
    return dict(parameters_per_seed=net.count, forward=forward, backward=backward,
                saved_tensors=len(saved), saved_logical_bytes=sum(saved),
                saved_storage_bytes=sum(storage.values()))


def endpoints(net, x, routes, shared):
    """Return [seed,well,plan]. Direct maps only need the final calendar vector."""
    if net.kind in ('D', 'Cal'):
        return torch.stack([net.direct(x, c[:, -1:])[..., 0] for c in routes], -1)
    if not shared:
        return torch.stack([net(x, c)[..., -1] for c in routes], -1)
    if net.kind == 'Sum':
        # Extra implementation diagnostic. The original Sum computes all ten terms per plan.
        prefix = net.direct(x, routes[0][:, :2])[..., -1] - x[:, -1]
        return torch.stack([net.direct(x, c[:, 2:])[..., -1] + prefix for c in routes], -1)
    return roll(net, x, routes, op='clear' if net.rule == 'clear' else 'base')[..., -1]


@torch.no_grad()
def query(models, x, routes):
    def combine(values):
        return values[0] if len(values) == 1 else torch.stack(values).mean(0)

    registered = combine([roll(m, x, routes, op='clear' if m.rule == 'clear' else 'base')[..., -1]
                          for m in models])
    results = {}
    for key, cs, shared in [('one_17', routes[2:3], False), ('four_shared', routes, True),
                            ('four_independent', routes, False)]:
        def call():
            return combine([endpoints(m, x, cs, shared) for m in models])

        actual = call()
        expected = registered[:, :, 2:3] if len(cs) == 1 else registered
        torch.testing.assert_close(actual, expected, atol=2.e-10, rtol=0.)
        trace = Trace()
        with trace:
            traced = call()
        torch.testing.assert_close(traced, actual, atol=2.e-10, rtol=0.)
        stats = trace.report()
        terms = 0
        for net in models:
            count = len(cs) if net.kind in ('D', 'Cal') else (34 if shared else 10*len(cs))
            terms += net.count*count
        assert stats['linear_mac'] == len(SEEDS)*len(x)*terms
        t = time.process_time()
        for _ in range(REPEATS):
            call()
        stats.update(cpu_seconds=(time.process_time()-t)/REPEATS,
                     max_abs_vs_registered=float((actual-expected).abs().max()))
        results[key] = stats
    return results


def main():
    setup()
    path = verify('main', 1)
    tr = inputs('main', 1)
    batch = tensors(tr)
    q = read_role('query')
    assert set(q) == {'x', 'dose'} and len(batch[0]) == 36
    x = torch.as_tensor(q['x'][:21])
    routes = plans(standard(tr, q['dose'][:21]))
    assert x.shape == (21, 3) and len(SEEDS) == 5 and torch.get_num_threads() == 1
    nets = {name: restore(path, name) for name in dict.fromkeys(k for group in GROUPS.values() for k in group)}
    measured = {k: training(net, batch) for k, net in nets.items()}
    methods = {}
    for name, group in GROUPS.items():
        members = [measured[k] for k in group]
        parts = [m[phase] for m in members for phase in ('forward', 'backward')]
        methods[name] = dict(members=group, parameters_per_seed=sum(m['parameters_per_seed'] for m in members),
                             train_linear_mac=sum(p['linear_mac'] for p in parts),
                             train_linear_mac_equiv=sum(p['linear_mac_equiv'] for p in parts),
                             largest_saved_storage_bytes=max(m['saved_storage_bytes'] for m in members),
                             query=query([nets[k] for k in group], x, routes))
    record = dict(script=sha(Path(__file__)), fits=sha(path/'done.json'), torch_version=str(torch.__version__),
                  day=1, threads=1, seeds=SEEDS, train_rows=36, query_rows=21, repeats=REPEATS,
                  training='One forward/loss/backward per member, no optimizer or updates. D2 is reused.',
                  mac='Executed ATen bmm and readout dots, one MAC per term. Equivalents also count standalone '
                      'multiplications for the readout input gradient. Excludes loss, additions and activations.',
                  memory='Saved logical bytes include repeated views. Storage counts distinct backing CPU buffers '
                         'including inputs and parameters per pass. Neither is peak process memory.',
                  timing='Uninstrumented CPU process time per menu, all seeds. Excludes calendars, I/O and scoring. '
                         'Sum four_shared is a separate algebraic check. Its original path repeats the prefix.',
                  training_members=measured, methods=methods)
    write('log/position_profile.json', record)


if __name__ == '__main__':
    main()
