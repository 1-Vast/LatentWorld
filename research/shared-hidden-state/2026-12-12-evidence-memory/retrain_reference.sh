# Run from an isolated EM12 root. Source files are copied into this new run only.
set -eu
source env.sh
V="$D/latentcellworld_validation_20261130/mirror/venv/bin/python"
old="$D/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration"
here="$PWD"
export PYTHONPATH="$PWD/official:$PWD/official_deps"
dst=official/research/baseline
if ! test -d "$dst"; then
    mkdir -p "$dst/production" "$dst/drug"
    cp -r test_suite/src test_suite/main.py official/
    cp "$old"/production/{config.json,sources.json,replay.py} "$dst/production/"
    cp -r "$old"/production/inputs "$dst/production/"
    cp "$old"/drug/{run.py,wells.npz,chains.npz,chain-index.npz} "$dst/drug/"
fi
cd "$dst"
test "$(tr -d '\r' < production/replay.py|sha256sum|cut -b1-64)" = feebc4ce3fed391144672891c9580265d31f2714b620b160a52da9eb468abb64
test "$(tr -d '\r' < production/config.json|sha256sum|cut -b1-64)" = 51d0a3174e596c5e0d8fb988c71eca477260485e24db7e31e42d236e6e7fa33b
test "$(tr -d '\r' < drug/run.py|sha256sum|cut -b1-64)" = e7b7d7ebac40a9f761f344a4a742a5d890536ab2b43adfcb90e72f79fba9c584
sha256sum -c <<'HASH'
4a584878949c15bec20933aaf5b199c060eda5b1d652fe1ca947930fcec52e0d  drug/wells.npz
70e6c98a6ecfa64c5ef2b2bf4b78a0e2167f400121f218bb733284fba320f8fd  drug/chains.npz
7b037ea54fa34da4ff6157a3beefd2ba446e22be4695c69fc6d7fbd556333af5  drug/chain-index.npz
HASH
"$V" - <<'PY'
import hashlib, json, pathlib
import numpy,scipy,torch,sklearn
print(numpy.__version__,scipy.__version__,torch.__version__,sklearn.__version__)
for name,h in json.load(open('production/sources.json'))['fingerprints'].items():
    assert hashlib.sha256(pathlib.Path('production/inputs',name).read_bytes()).hexdigest()==h
PY
sha256sum ../../main.py ../../src/*.py ../../src/world/*.py ../../src/tasks/*.py production/inputs/*.npz production/{replay.py,config.json,sources.json} drug/{run.py,wells.npz,chains.npz,chain-index.npz} > "$here/evidence/official_inputs.sha256"
"$V" -B -u production/replay.py
for stage in A B score;do "$V" -B -u drug/run.py "$stage";done
