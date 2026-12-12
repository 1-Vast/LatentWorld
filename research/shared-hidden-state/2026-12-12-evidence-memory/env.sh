set -eu
D=/root/autodl-tmp
SITE="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
export PYTHONPATH="$PWD:$SITE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
P=${P:-/root/miniconda3/bin/python}
mkdir -p evidence log arrays fits
