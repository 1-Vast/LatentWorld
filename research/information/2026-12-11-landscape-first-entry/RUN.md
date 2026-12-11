# 授权服务器复算

研究目录为 `/root/autodl-tmp/lcw_landscape_first_entry_20261211`。原始面板、训练参考图、模型参数、逐细胞状态、所有动作与时距的完整预测均保存在服务器。相关源面板的制作、校正和原始行标识见[来源审计](../../multistep-intervention/2026-12-11-branch-predictive-flow/SOURCES.md)。本地只保留代码、分日汇总、复算及哈希。

```bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_landscape_first_entry_20261211"
P=/root/miniconda3/bin/python
PANEL="$D/lcw_branch_predictive_flow_20261211/ekar_source/panel"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_within_stage_ekar_20261211:$D/lcw_pseudotime_shared_flow_20261211:$D/lcw_end_to_end_pretraining_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
for spec in 'main .75' 'lower .60' 'upper .90'; do
  set -- $spec
  "$P" -B first_entry.py "$PANEL" "runs/reproduce_$1" --threshold "$2"
  diff -qr "runs/$1" "runs/reproduce_$1"
done
"$P" -B replay.py "$PANEL" runs/reproduce_main > runs/reproduce_verification.json
cmp runs/verification.json runs/reproduce_verification.json
sha256sum -c --quiet runs/archive.sha256
```

[主评分](scores.json) · [60 分位](scores_q60.json) · [90 分位](scores_q90.json) · [独立复算及补充诊断](verification.json) · [哈希清单](archive.sha256)
