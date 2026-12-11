# Phase IV-R2 复现

从 [报告](REPORT.md) 开始。旧的合成复跑、续跑和静态 Smoke 使用不同评价条件，比较表保留相应阶段标签。

## 远程工作目录和环境

新结果原始目录为 `/root/autodl-tmp/latentcellworld_phase4_r2_20261130/continuation`。保留的权重见 `results/continuation/checkpoints.sha256`。远端调用用 `D:/cell/remote/latentcellworld_validation/phase4_session.py` 或同目录 `connect.py`。会话工具使用隐藏式凭据输入与固定主机公钥验证。先将 `scripts` 中所需入口、`manifests/data_audit.json` 和 `results/r22_data_smoke_1/static.npz` 上传到一个新的远端运行目录，以保留原始运行产物。

```bash
cd /root/autodl-tmp
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=latentcellworld_validation_20261130/mirror/venv/bin/python
R=latentcellworld_phase4_r2_20261130/replay
P=latentcellworld_validation_20261130/mirror/benchmark_cpu
TABULA='datatset/CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad'

"$PY" -B -m pytest -q -p no:cacheprovider
"$PY" -B "$R/synthetic_attribution.py" --parent "$P" --out "$R/r21" --seeds 7 17 29

for seed in 7 17 29; do
  for arm in ae jepa random_anchor; do
    "$PY" -B "$R/tabula_budget.py" --data "$R/static.npz" --out "$R/r22_${arm}_${seed}" \
      --arm "$arm" --seed "$seed" --steps 2000 --batch 64 --lr 0.0003 --device cuda
  done
done

for study in cuomo jerber; do
  "$PY" -B "$R/observation_data.py" --root datatset --tabula "$TABULA" --static "$R/static.npz" \
    --study "$study" --out "$R/$study"
  for seed in 7 17 29; do
    "$PY" -B "$R/observation_probe.py" --data "$R/$study" --audit "$R/data_audit.json" \
      --atlas "$R/static.npz" --models "$R" --out "$R/r23_${study}_${seed}" --study "$study" --seed "$seed"
  done
done

"$PY" -B "$R/spatial_static.py" --data datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad \
  --out "$R/r25_basic"
```

下载逐运行回执、划分、逐群体结果和空间结果后，本地运行 `python -B research/phase4_r2/scripts/summarize_evidence.py` 生成统一比较表、消融对照和图。脚本依赖 Matplotlib。`SHA256SUMS` 路径相对于本实验目录，两份打包回传的哈希也单列在 [回传清单](manifests/remote_transfer.sha256)。

R2.1 补充优化复现。脚本从历史合成 benchmark 加载冻结表示和已有终点 checkpoint。

```bash
"$PY" -B "$R/synthetic_optimization.py" --parent "$P" --out "$R/optimization" --steps 480 --seeds 7 17 29
```

Reactome 静态程序试跑使用远端 `continuation/reactome_panel` 和 `reactome_biological_anchor_*` 及 `reactome_random_anchor_*` 回执。回传包哈希见 `manifests/remote_transfer.sha256`。

Reactome 程序的远程复现以项目根目录为当前目录，先上传 `reactome_programs.py`、当前 `tabula_budget.py` 和 `observation_probe.py`。使用与 Pilot-A 相同的环境、档案、采样和预算。

```bash
"$PY" -B "$R/reactome_programs.py" --mapping "$R/Ensembl2Reactome.txt" --atlas "$R/static.npz" --out "$R/reactome_panel"
for seed in 7 17 29; do
  for arm in biological_anchor random_anchor; do
    "$PY" -B "$R/tabula_budget.py" --data "$R/static.npz" --out "$R/reactome_${arm}_${seed}" \
      --arm "$arm" --program-matrix "$R/reactome_panel/programs.npy" --seed "$seed"
  done
  for study in cuomo jerber; do
    "$PY" -B "$R/observation_probe.py" --data "$R/$study" --audit "$R/data_audit.json" \
      --atlas "$R/static.npz" --models "$R" --out "$R/r23_reactome_${study}_${seed}" \
      --study "$study" --seed "$seed" --program-arms
  done
done
```

Parse RNA 基线使用 `parse_100k_audit.json` 的预先冻结供体四折。将审计清单和 `parse_rna_baselines.py` 上传至复跑目录。

```bash
"$PY" -B "$R/parse_rna_baselines.py" --data 'datatset/Human Cytokine Dictionary/Parse_100K_PBMC_cytokines.h5ad' \
  --audit "$R/parse_100k_audit.json" --atlas "$R/static.npz" --tabula "$TABULA" --out "$R/parse_rna"
```

```bash
"$PY" -B "$R/spatial_structured.py" --data datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad \
  --out "$R/spatial_structured" --steps 500 --seeds 7 17 29
```

SE‑600M 的来源与部署哈希见 [远端 SHA‑256](manifests/se600m_remote.sha256)。兼容推断使用上游 State 提交 `9bbfe78a434a55205e4de834e1ea99f85f7a3add`。脚本 `se600m_input.py` 准备冻结面板和基因符号，`se600m_embed.py` 严格加载权重并检查行顺序和有限性，`observation_probe.py --se600m` 复用已经冻结的分折。

Parse 的抽样档案和对照使用相同基因和预冻结供体四折。

```bash
"$PY" -B "$R/parse_sampled_clouds.py" --data 'datatset/Human Cytokine Dictionary/Parse_100K_PBMC_cytokines.h5ad' \
  --audit "$R/parse_100k_audit.json" --atlas "$R/static.npz" --tabula "$TABULA" --clouds --out "$R/parse_clouds"
"$PY" -B "$R/parse_predictor.py" --clouds "$R/parse_clouds/clouds.npz" --audit "$R/parse_100k_audit.json" --models "$R" --out "$R/parse_predictor"
"$PY" -B "$R/parse_distribution.py" --clouds "$R/parse_clouds/clouds.npz" --audit "$R/parse_100k_audit.json" --models "$R" --out "$R/parse_distribution"
```

## 冻结检查点追加验证

使用已验证的续跑档案和权重，输出写入新的复跑目录。`archive` 下的输入与保留检查点具体哈希见各项远端回执。

```bash
archive=latentcellworld_phase4_r2_20261130/continuation
resources=latentcellworld_phase4_r2_20261130/resources
state_src="$resources/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"

"$PY" -B "$R/tabula_diagnostics.py" --data "$archive/static.npz" --models "$archive" \
  --out "$R/tabula_diagnostics" --device cuda

for study in cuomo jerber; do
  study_data="$archive/$study"
  extra=()
  if [ "$study" = cuomo ]; then extra+=(--log2-input); fi
  if [ "$study" = jerber ]; then study_data="$archive/jerber_cp10k"; fi
  "$PY" -B "$R/se600m_input.py" --study "$study_data" --tabula "$TABULA" \
    --out "$R/se_${study}_input.h5ad" "${extra[@]}"
  PYTHONPATH="$resources/embedding_compat:$state_src" "$PY" -B "$R/se600m_embed.py" \
    --model "$resources/se600m" --input "$R/se_${study}_input.h5ad" \
    --output "$R/se_${study}_result.h5ad" --vectors "$R/se_${study}.npy"
  "$PY" -B "$R/observation_probe.py" --data "$study_data" --audit "$archive/data_audit.json" \
    --atlas "$archive/static.npz" --models "$archive" --out "$R/r23_se_${study}_7" \
    --study "$study" --seed 7 --se600m "$R/se_${study}.npy"
done

"$PY" -B "$R/parse_se600m.py" --clouds "$archive/parse_clouds/clouds.npz" \
  --tabula "$TABULA" --out "$R/se_parse_input.h5ad"
PYTHONPATH="$resources/embedding_compat:$state_src" "$PY" -B "$R/se600m_embed.py" \
  --model "$resources/se600m" --input "$R/se_parse_input.h5ad" --output "$R/se_parse_result.h5ad"
"$PY" -B "$R/parse_se600m.py" --clouds "$archive/parse_clouds/clouds.npz" \
  --embedding "$R/se_parse_result.h5ad" --audit "$archive/parse_100k_audit.json" \
  --out "$R/parse_se600m_receipt.json"

"$PY" -B "$R/parse_generator_replay.py" --clouds "$archive/parse_clouds/clouds.npz" \
  --audit "$archive/parse_100k_audit.json" --models "$archive" \
  --predictor "$archive/parse_predictor" --distribution "$archive/parse_distribution" \
  --out "$R/parse_generator_replay"

PYTHONPATH=".:$resources/spatial_deps" "$PY" -B "$R/spatial_matched.py" \
  --data datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad \
  --program-manifest "$archive/reactome_panel/program_manifest.json" \
  --prior "$archive/spatial_structured/receipt.json" --out "$R/spatial_matched" --device cuda
PYTHONPATH=".:$resources/spatial_deps" "$PY" -B "$R/spatial_graph_baseline.py" \
  --data datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad \
  --graphs "$R/spatial_matched" --out "$R/spatial_graph_baseline.json"
```

## 失败与异常结果复核

在本地 Windows 从本目录调用脚本。脚本在临时目录复现 `coords.npy` 的覆盖失败及释放映射后的重写行为，并读取现有回执重算逐供体配对差。Cuomo 和 Jerber 在每个留出轴内先对同一供体的阶段、组及种子配对差求均值。Parse 在固定折、种子及抽样重复内配对，再按供体汇总。NumPy 版本记录在输出中。

```powershell
python -B scripts/recheck_failures.py
```

[已存档的复核输出](results/failure_recheck.json) · [汇报中的失败复盘](REPORT.md#失败与不及预期结果复盘)
