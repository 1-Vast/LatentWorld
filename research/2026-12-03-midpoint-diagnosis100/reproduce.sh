set -eu
study=/root/autodl-tmp/lcw_midpoint_diagnosis100_20261203
dest=${1:?pass a fresh output directory}
mkdir -p "$dest"
cd "$dest"
test ! -e results
ln -s "$study/raw" raw
export PYTHONPATH="$study:$study/deps:/root/autodl-tmp/lcw_functional_branch30_20261203/deps:/root/autodl-tmp/lcw_functional_branch30_20261203:/root/autodl-tmp/lcw_cvbranch30_20261203:/root/autodl-tmp/lcw_etg20_20261203/tensor:/root/autodl-tmp/lcw_etg20_20261203/scaling/v4:/root/autodl-tmp/lcw_three_tests_20261202a/deps-official:/root/autodl-tmp/lcw_server_rollout_20261201/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/root/miniconda3/bin/python
"$py" -Bu "$study/experiment.py" develop > development.log
lock=$(sha256sum results/lock.json | cut -d' ' -f1)
"$py" -Bu "$study/experiment.py" test "$lock" > test.log
"$py" -Bu "$study/cross_origin.py" > lung.log
"$py" -Bu "$study/alk.py" > alk.log
"$py" -Bu "$study/passage.py" > passage.log
"$py" -Bu "$study/diagnostics.py" > diag.log
"$py" -Bu "$study/verify.py" > verify.log
"$py" - "$study" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
src=Path(sys.argv[1])/"results"; dst=Path("results")
names=["lock.json","summary.json","lung.json","alk.json","passage.json","diagnostics.json","audit.json"]
for n in names:assert json.loads((src/n).read_text())==json.loads((dst/n).read_text()),n
count=0
for file in ("frozen_baselines.npz","predictions.npz","lung_predictions.npz","alk_predictions.npz","passage_predictions.npz","diagnostic_predictions.npz"):
    with np.load(src/file) as a,np.load(dst/file) as b:
        assert a.files==b.files
        for k in a.files:assert np.array_equal(a[k],b[k]),(file,k)
        count+=len(a.files)
result=dict(equal_records=names,equal_arrays=count)
(dst/"repeat.json").write_text(json.dumps(result,indent=2))
print(result)
PY
