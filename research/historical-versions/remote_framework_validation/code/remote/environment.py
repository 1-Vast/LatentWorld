import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

project, out = map(Path, sys.argv[1:])
packages = {item.metadata['Name'].lower(): item.version for item in metadata.distributions()}
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'],
                     text=True, capture_output=True, check=False)
environment = {
    'host': platform.node(),
    'system': platform.platform(),
    'python': sys.version,
    'executable': sys.executable,
    'packages': {name: packages.get(name) for name in ('torch', 'numpy', 'pytest', 'anndata', 'h5py', 'scipy', 'pandas', 'rdkit')},
    'cuda_runtime': torch.version.cuda,
    'cuda_available': torch.cuda.is_available(),
    'bf16_supported': torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    'gpu': gpu.stdout.strip(),
}
(out / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
paths = []
for path in sorted((project / 'datatset').rglob('*')):
    if path.is_file():
        paths.append({'path': str(path.relative_to(project)), 'bytes': path.stat().st_size})
(out / 'dataset_inventory.json').write_text(json.dumps(paths, indent=2) + '\n')
