# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_held_query_allocation_20261211。既有 RNA 冻结模型和训练输入来自下列已归档路径。新结果的逐克隆预测、核选择和公共读出结果都留在 runs 下。

~~~bash
D=/root/autodl-tmp
PY=/root/miniconda3/bin/python
W="$D/lcw_clonal_rna_branch_flow_20261211"
B="$D/lcw_rna_barcode_state_20261211"
H="$D/lcw_v5_report10_20261203/history"
DNA="$D/lcw_barcode_flow.EWRZ8MK4"
P="$D/lcw_wm989_cross_assay_20261211/results/sensitivity"
export PYTHONPATH="$D/lcw_wm989_cross_assay_20261211:$W:$B:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(--groups "$H/wm989_groups.tsv" --counts "$H/wm989_counts.npz" \
  --genes "$D/lcw_multistream_20261203/reuse/data/wm989_genes.txt" --routes "$H/wm989_routes.json" \
  --run "$W/run" --prior "$P" --cut "$B/cut" --pooled "$DNA/counts-pooled.npz" \
  --primary "$DNA/counts-primary.npz")
"$PY" -B allocation.py "${args[@]}" --out runs/primary
"$PY" -B shared_head.py "${args[@]}" --out runs/shared
"$PY" -B verify.py runs/primary runs/shared "$P/frozen"
~~~
