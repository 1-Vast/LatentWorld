set -eux
run=$(cd "$(dirname "$0")" && pwd)
python="$run/venv/bin/python"
index=https://mirrors.aliyun.com/pypi/simple/
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=35 PIP_RETRIES=1
"$python" "$run/fetch_torch_dependencies.py" "$run"
"$python" -m pip install --index-url "$index" "$run/dependency_wheels/"*.whl "$run/wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl" "nvidia-nvjitlink-cu12==12.1.105"
"$python" -m pip check
"$python" -m pip freeze > "$run/pip_freeze.txt"
LCW_PYTHON="$python" bash "$run/run.sh"

