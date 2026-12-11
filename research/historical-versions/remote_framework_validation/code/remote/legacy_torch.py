from pathlib import Path
import runpy
import sys

import torch

# PyTorch 2.1 exposes the same CUDA scaler API under torch.cuda.amp.
if not hasattr(torch.amp, 'GradScaler'):
    def cuda_scaler(device, **options):
        if device != 'cuda':
            raise ValueError(f'Legacy CUDA scaler cannot handle {device}')
        return torch.cuda.amp.GradScaler(**options)

    torch.amp.GradScaler = cuda_scaler

arguments = sys.argv[1:]
if arguments[0] == '-m':
    sys.argv = arguments[1:]
    runpy.run_module(arguments[1], run_name='__main__', alter_sys=True)
else:
    sys.argv = arguments
    sys.path.insert(0, str(Path(arguments[0]).resolve().parent))
    runpy.run_path(arguments[0], run_name='__main__')
