# Reproduction on the authorized server

Root: /root/autodl-tmp/lcw_origin30_20261203.yUxdyC. Source matrices, model weights, label splits and predictions are stored here or in the referenced previous raw-data folder on this server. Run in a clean sibling directory with the scripts, yang.zip and the input files linked; do not overwrite archived scores.

```bash
export PATH=/root/miniconda3/bin:$PATH
export BASEOLD=/root/autodl-tmp/lcw_culture30_20261203.n3DUWt
export PYTHONPATH=/root/autodl-tmp/lcw_functional_branch30_20261203/deps
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python prepare.py
python fingerprint.py
python model.py
python evaluate.py
python decompose.py
python audit.py
python verify_components.py
```

For inference use the frozen `adapter-weights.pkl` with `response_adapter.predict`. Pass a matrix with two numeric columns (pre-treatment fitted log density, pre-treatment robust log growth per day), peer baseline descriptors computed from other measured origins before dosing, process context labels and hours. The accompanying fit is valid only for the studied contexts, first drug and dose. A new assay needs its own training cohorts, scale and independent validation. For a novel drug, include the drug and exposure in the new process context at training. When peers are missing pass None. The default releases the common reference and separately returns the candidate terms where available.