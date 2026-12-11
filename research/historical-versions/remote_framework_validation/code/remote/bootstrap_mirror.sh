set -eux
run=$(cd "$(dirname "$0")" && pwd)
/root/miniconda3/bin/python -m venv "$run/venv"
python="$run/venv/bin/python"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=40 PIP_RETRIES=1
index=https://mirrors.aliyun.com/pypi/simple/
bash "$run/fetch_torch.sh" > "$run/torch_download.log" 2>&1 &
wheel_pid=$!
"$python" -m pip install --index-url "$index" 'numpy==1.26.4' 'pytest==8.3.5' 'anndata==0.10.9' 'h5py==3.12.1' 'scipy==1.14.1' 'pandas==2.2.3' 'rdkit==2024.9.6'
"$python" "$run/audit_metadata.py" /root/autodl-tmp/datatset "$run/dataset_metadata.json"
wait "$wheel_pid"
"$python" -m pip install --index-url "$index" "$run/wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl"
"$python" -m pip check
LCW_PYTHON="$python" bash "$run/run.sh"
