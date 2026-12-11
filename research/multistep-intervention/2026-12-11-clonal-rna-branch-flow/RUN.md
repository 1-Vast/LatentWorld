# 在授权服务器复算

本轮目录为 `/root/autodl-tmp/lcw_clonal_rna_branch_flow_20261211`。完整权重、逐样本预测、分支真值、单细胞计数与模型中间态均在该目录。本文的相对路径以它为工作目录。可在另一空目录复跑，复制本包的 Python、R 源文件，指向同一只读输入。

```bash
D=/root/autodl-tmp
H=$D/lcw_v5_report10_20261203/history
G=$D/lcw_multistream_20261203/reuse/data/wm989_genes.txt
B=$D/lcw_barcode_flow.EWRZ8MK4/counts-pooled.npz
PY=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
args=(--groups "$H/wm989_groups.tsv" --counts "$H/wm989_counts.npz" --genes "$G" --routes "$H/wm989_routes.json")
"$PY" -B run_wm.py "${args[@]}" --out run
"$PY" -B verify_wm.py "${args[@]}" --run run
"$PY" -B strict_flow.py "${args[@]}" --run run --out strict
"$PY" -B baseline_gdna.py run "${args[@]}" --wm run --gdna "$B" --out gdna
"$PY" -B verify_strict.py "${args[@]}" --strict strict --gdna gdna --run run --out strict_verification.json
"$PY" -B matched_direct.py "${args[@]}" --run run --strict strict --out direct
"$PY" -B verify_direct.py --strict strict --run run --direct direct --counts "$H/wm989_counts.npz"
"$PY" -B tied_memory.py --strict strict --counts "$H/wm989_counts.npz" --out tied
"$PY" -B tied_memory.py --strict strict --counts "$H/wm989_counts.npz" --out residual_shared --residual-only
"$PY" -B strict_matching.py --strict strict --counts "$H/wm989_counts.npz" --out matching
```

作者原始 RData 已在远程以官方 MD5 校验。每个稀疏计数位点按原始细胞标识处理。R 只需 base，服务器实际使用私有目录解包的 Ubuntu R 4.1.2。已有 R 环境可使用下列命令；该服务器也可用 `R_HOME="$PWD/runtime/usr/lib/R"` 并导出其 lib 至 `LD_LIBRARY_PATH`，然后调用 `"$R_HOME/bin/exec/R" --vanilla --slave -f extract_cells.R --args ...`。[作者 RNA 对象](https://doi.org/10.6084/m9.figshare.25021742)

```bash
echo '7bfb3e072e8a091cdf2dafe1659b2461  all_data_final_lineages.RData' | md5sum -c
Rscript --vanilla extract_cells.R all_data_final_lineages.RData "$H/wm989_groups.tsv" CELLS
"$PY" -B make_halves.py --cells CELLS --genes "$G" --reference "$H/wm989_counts.npz" --out HALVES --splits 5
"$PY" -B assay_halves.py --root HALVES --reference "$H/wm989_counts.npz" --run run --out assay_halves.json
"$PY" -B future_cdf.py --cells CELLS --strict strict --out cdf
"$PY" -B cdf_arms.py cdf
"$PY" -B verify_cdf.py --cells CELLS --halves HALVES --strict strict --cdf cdf --out cdf_verification.json
"$PY" -B diagnose.py --strict strict --assay assay_halves.json --out diagnostic
```

远程的 `run/`、`strict/`、`gdna/`、`direct/`、`matching/`、`tied/` 包含各折权重、预测或从已标明的训练源冻结复用的参数。`CELLS/`、`HALVES/`、`cdf/`、`diagnostic/` 保留稀疏计数、分半归属及每次诊断的数据。矩阵和预测有生物样本标识，可在原始来源中反查。Python 依赖 NumPy、SciPy、pandas。[严格核验](strict_verification.json) · [直接对照核验](direct_verification.json) · [分半提取回执](extraction.json)

共享转移、gDNA 和直接对照均已从归档权重重放。另以原始细胞重算了未来分布检验的 1,280 行克隆对结果，最大差小于 4.5×10⁻¹⁶。完整远程文件的相对路径、字节和 SHA256 见[科学产物清单](remote_manifest.json)。[分布核验](cdf_verification.json)
