set -eux
here=$(cd "$(dirname "$0")" && pwd)
base=$(dirname "$here")
project=/root/autodl-tmp
venv="$here/diagnostic_venv"
/root/miniconda3/bin/python -m venv --system-site-packages "$venv"
python="$venv/bin/python"
"$python" -m pip install --no-index --no-deps --find-links "$base/wheelhouse" 'h5py==3.12.1'
"$python" "$here/audit_metadata.py" "$project/datatset" "$here/dataset_metadata.json"
"$python" -m pip install --no-index --find-links "$base/wheelhouse" 'pytest==8.3.5' 'anndata==0.10.9' 'scipy==1.14.1' 'pandas==2.2.3' 'rdkit==2024.9.6'
cd "$project"
export PYTHONPATH="$project" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python" "$here/legacy_torch.py" -m pytest -q -ra -p no:cacheprovider
