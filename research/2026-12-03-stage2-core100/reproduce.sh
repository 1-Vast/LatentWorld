set -eu
study=/root/autodl-tmp/lcw_stage2_core100_20261203
dest=${1:?provide an empty remote output directory}
mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
test ! -e "$dest/results/lock.json"
cd "$dest"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$study/framework:/root/autodl-tmp/lcw_functional_branch30_20261203:/root/autodl-tmp/lcw_cvbranch30_20261203:/root/autodl-tmp/lcw_etg20_20261203/tensor:/root/autodl-tmp/lcw_etg20_20261203/scaling/v4:/root/autodl-tmp/lcw_three_tests_20261202a/deps-official:/root/autodl-tmp/lcw_server_rollout_20261201/deps"
py=/root/miniconda3/bin/python
"$py" -Bu "$study/run100.py" dev > development.log
lock=$(sha256sum results/lock.json | cut -d' ' -f1)
"$py" -Bu "$study/run100.py" test --lock "$lock" > scoring.log
"$py" -Bu "$study/gate.py" > gate.log
"$py" -Bu "$study/integration.py" > integration.log
"$py" -Bu "$study/check.py" > audit.log
"$py" -Bu "$study/external_test.py" > external.log
"$py" -Bu "$study/export_fit.py" > export.log
"$py" -Bu "$study/check_external.py" > external_audit.log
"$py" -Bu "$study/round_report.py"
"$py" - "$study" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
source = Path(sys.argv[1])/'results'
target = Path('results')
files = ['lock.json','summary.json','gate_summary.json','integration.json','external_summary.json','audit.json']
for name in files:
    assert json.loads((source/name).read_text()) == json.loads((target/name).read_text()), name
n = 0
for name in ('predictions.npz','gated_predictions.npz','calibrated_predictions.npz','external/wm989.npz','external/lung.npz'):
    with np.load(source/name) as a, np.load(target/name) as b:
        assert a.files == b.files
        for k in a.files:
            assert np.array_equal(a[k], b[k]), (name, k)
        n += len(a.files)
receipt = dict(equal_json=files, identical_prediction_arrays=n)
(target/'repeat_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(receipt)
PY
