#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while kill -0 "$1" 2>/dev/null && (( $(find artifacts -name '*.npz' | wc -l) < 60 )); do sleep 5; done
test "$(find artifacts -name '*.npz' | wc -l)" -eq 60
"$PY" score.py > score.log
mkdir -p poison
"$PY" - <<'PY'
import numpy as np
data=np.load('cells.npz')
d={k:data[k] for k in data.files}
mask=d['fold']==0
rng=np.random.default_rng(1919)
d['target'][mask,1:]=rng.normal(100,10,size=d['target'][mask,1:].shape)
np.savez_compressed('poison/cells.npz',**d)
PY
(cd poison && "$PY" ../experiment.py --folds 0 --seeds 71 > poison.log)
"$PY" verify.py > verify.log
sha256sum PRE-REGISTERED.md prepare_cells.py experiment.py score.py verify.py run_checks.sh cells.npz scores.json verification.json > checksums.txt
echo done
