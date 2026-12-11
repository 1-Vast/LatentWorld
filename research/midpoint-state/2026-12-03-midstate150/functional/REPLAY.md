# Server replay

The principal run is stored under the following directory. The two raw-data dependencies are the immutable Howard and Yang locations in data.py. Lung verification uses the public Criscione source workbooks and RNA under the archived functional study.

~~~bash
ROOT=/root/autodl-tmp
EXP=$ROOT/lcw_midstate150_functional_20261203
PY=$ROOT/latentcellworld_validation_20261130/mirror/venv/bin/python
export PYTHONPATH=$ROOT/lcw_functional_branch30_20261203/deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=$(mktemp -d "$ROOT/lcw_midstate150_functional_replay.XXXXXX")
cp "$EXP"/*.py "$EXP"/PROTOCOL.md "$EXP"/RNA-PROTOCOL.md "$OUT"
ln -s "$EXP/before_extraction" "$OUT/before_extraction"
cd "$OUT"
"$PY" rounds.py
"$PY" test_frozen.py
"$PY" lung.py
"$PY" invariance.py
"$PY" collapse.py
"$PY" verify.py
"$PY" simulation.py
"$PY" check_simulation.py
"$PY" intersection_test.py
"$PY" source_gate.py
"$PY" intersection_check.py
~~~

The frozen archive fixes candidate parameter paths and the independently scored source matrices. For the lung panel, the complete predictions, training-only axes, condition shifts and fitted vectors are stored in the lung NPZ output files. The compact functional summary is held locally. Source arrays, training and complete model forecasts belong on the authorized server.
