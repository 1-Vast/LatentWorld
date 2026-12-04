#!/usr/bin/env bash
set -euo pipefail
repo="${WORLD_REPO:?set WORLD_REPO to the v4.1 source checkout}"
py="${PYTHON_EXE:-python}"
cells="${LARRY_CELLS:?set LARRY_CELLS to cells.npz}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
mkdir -p artifacts
for fold in 0 1 2 3 4; do
    panel="artifacts/fold$fold.npz"
    "$py" prepare_larry.py "$cells" "$panel" --fold "$fold"
    for model in native lowrank mlp; do
        for weight in 0 0.5; do
            tag="artifacts/$fold-$model-$weight"
            "$py" train_panel.py fit "$panel" "$tag.pt" --device cuda --steps 24 --seed 71 --config config.json --operator "$model" --branch "$weight" --interaction "$weight" --comparison paths > "$tag-fit.json"
            "$py" train_panel.py evaluate "$panel" "$tag.pt" --device cuda --predictions "$tag.npz" > "$tag-eval.json"
        done
    done
done
"$py" verify_method.py
