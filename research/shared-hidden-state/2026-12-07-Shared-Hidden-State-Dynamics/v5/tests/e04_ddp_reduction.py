"""Check actual DDP gradients against the unsplit reconstruction objective."""
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from e04_train_ddp_reduction import dispersion_loss, reconstruction_loss


def main():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    output = {}
    for name, masks in {
        'unequal_gene_counts': [[1, 0, 0, 1], [1, 1, 0, 0]],
        'empty_local_observed': [[0, 0, 0, 0], [1, 1, 0, 0]],
        'empty_global_observed': [[0, 0, 0, 0], [0, 0, 0, 0]],
    }.items():
        x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
        visible = torch.tensor(masks, dtype=torch.bool)
        available = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
        model = torch.nn.Linear(2, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(.1)
        baseline = torch.nn.Linear(2, 4, bias=False, dtype=torch.float64)
        baseline.load_state_dict(model.state_dict())
        wrapped = DistributedDataParallel(model)
        local = slice(rank, rank + 1)
        error = wrapped(x[local]).square()
        loss = reconstruction_loss(error, visible[local], available[local], 2)
        loss.backward()

        full_error = baseline(x).square()
        masked = available & ~visible
        expected = full_error[masked].mean()
        if visible.any():
            expected = expected + .15 * full_error[visible].mean()
        expected.backward()
        combined_loss = loss.detach().clone()
        dist.all_reduce(combined_loss)
        torch.testing.assert_close(combined_loss / 2, expected.detach(), rtol=0, atol=1e-12)
        torch.testing.assert_close(model.weight.grad, baseline.weight.grad, rtol=0, atol=1e-12)
        # Reproduce the old formula on the only case with both denominators populated.
        receipt = {'pooled_loss': expected.item(),
                   'max_gradient_error': (model.weight.grad - baseline.weight.grad).abs().max().item()}
        if name == 'unequal_gene_counts':
            old_error = baseline(x).square()
            old_loss = sum(old_error[i][masked[i]].mean() + .15 * old_error[i][visible[i]].mean()
                           for i in range(2)) / 2
            old_gradient, = torch.autograd.grad(old_loss, baseline.weight)
            receipt['old_max_gradient_error'] = (old_gradient - model.weight.grad).abs().max().item()
            assert receipt['old_max_gradient_error'] > 0.01
        output[name] = receipt
    features = torch.tensor([[0., 0.], [0.1, 0.2], [1., 0.], [1.2, 0.1]], dtype=torch.float64)
    encoder = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        encoder.weight.copy_(torch.tensor([[1., 0.], [0.15, 1.]], dtype=torch.float64))
    wrapped = DistributedDataParallel(encoder)
    shard = features.chunk(2)[rank]
    old = dispersion_loss(wrapped(shard), 1)
    old.backward()
    old_gradient = encoder.weight.grad.clone()
    encoder.zero_grad()
    pooled = dispersion_loss(wrapped(shard), 2)
    pooled.backward()
    reference = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    reference.load_state_dict(encoder.state_dict())
    expected = dispersion_loss(reference(features), 1)
    expected.backward()
    torch.testing.assert_close(pooled, expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(encoder.weight.grad, reference.weight.grad, rtol=0, atol=1e-12)
    difference = (old_gradient - reference.weight.grad).abs().max().item()
    assert difference > 0.01
    output['dispersion'] = {
        'pooled_loss': expected.item(),
        'old_max_gradient_error': difference,
        'max_gradient_error': (encoder.weight.grad - reference.weight.grad).abs().max().item(),
    }
    if rank == 0:
        Path(sys.argv[1]).write_text(json.dumps(output, indent=2) + '\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
