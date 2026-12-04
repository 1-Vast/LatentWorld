set -eu
cd /root/autodl-tmp/lcw_innovation15_external.fUSAbDbx
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
until gzip -t *.gz 2>/dev/null; do sleep 12; done
sha256sum -c frozen-protocol.sha256 addendum.sha256 controls.sha256
"$PY" external.py freeze locked
"$PY" external.py freeze replay
"$PY" external.py score locked
"$PY" external.py score replay
"$PY" verify_external.py
cat verification.json
