# v4 服务器实验、复算入口与来源

实验在 2026-12-02 完成。完整预测、各外折开发轨迹和权重位于服务器 `/root/autodl-tmp/lcw_v4_integration_20261202`。公开仓库保留脚本、协议、数据指纹和聚合结果。十轮在 NumPy 1.26.4 下运行。原生模型采用 PyTorch 2.5.1、CPU、FP32。

| 内容 | 服务器归档 | 可核对的结果 |
|---|---|---|
| 上轮三项研究的独立回放 | `prior-replay/`，完整原始输入与逐条预测来自 `/root/autodl-tmp/lcw_stage3_evidence_20261202c` | `verify.py`、`swaps.py` 的两个输出与原服务器回执逐字节相同，SHA-256 分别为 `0bb59ee82001f5b68f671b4b904136e1af64c6b371d6316eeb048cdc5f1d72ab`、`549b7caa58a4a2e3cd2e1eb4eaed04fe38afab066fd5f7435c748765ea033afa`。[核验脚本](../../state-prediction/2026-12-02-stage3-evidence/verify.py) · [错换结果](../../state-prediction/2026-12-02-stage3-evidence/diagnostics.json) |
| 新十轮研究 | `run/{donor,clone}-fold*/` 中的 `dev.npz`、`test.npz`、`fit.pkl`、`trace.json` | 读取同一份原始供体与克隆归档，由独立脚本重建分折、候选、取舍和评分。输入和冻结执行脚本哈希见[训练回执](trial-receipt.json)，逐折复核见[独立回执](verification.json)。 |
| 正式单段实验 | `native/group-wells.npz`、`native/native-{19,43}.pt`、`native/eval-{19,43}.json` | 原始井、64 个基因和原始细胞索引来自 `/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration/drug/`。对两种子的全部 191 对实测 RNA 差，重新计算对照误差、分组权重和参照覆盖，核对权重种子、软件版本及输入哈希。[双种子复算](native-verification.json) |
| 正式多步历史回放 | `native/jerber.json`、`native/a549.json` | 同一发布代码加载既有基础与序列模型。核对每条路径的动作和时距，独立统计两步末动作比较的实际覆盖。[旧模型验收](native-verification.json) |
| 有真实末段分叉的评分回放 | `donor-controls.json`、`run/donor-fold*/test.npz` | 用正式分支评分代码对冻结的研究模型末端差进行统计。三折合计 12 位供体、72 对双臂末端，重新核算 256 个实际探针上的组平均；预测四臂重心按零固定，逐一检查可重建全部原始两两差。[复核回执](donor-controls.json) |

从仓库根目录可用以下命令在已有原始归档的服务器重新生成这些结果。实验输出目录用新路径即可。两个面板的来源与筛选记录见[冻结实验协议](PROTOCOL.md)。协议发布稿将服务器冻结文本中的接受阈值改排为同一数值的 Unicode 上标，执行代码和决策阈值均可用指纹核对。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=research/2026-12-02-v4-integration
prior=/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration
python "$study/trials.py" --out run
python "$study/verify_trials.py" --out run --write run/verification.json
python "$study/replay_donor_controls.py" --trials run --out donor-controls.json
python "$study/native_panel.py" --wells "$prior/drug/wells.npz" --indices "$prior/drug/raw-indices.npz" --out native
for seed in 19 43; do
  python main.py fit --data native/group-wells.npz --parent "$prior/production/artifacts/base.pt" --transfer inherit --out "native/native-${seed}.pt" --steps 72 --batch 8 --cap 10 --lr .001 --eval-every 24 --flow-steps 3 --device cpu --seed "$seed"
  python main.py evaluate-rollout --data native/group-wells.npz --checkpoint "native/native-${seed}.pt" --out "native/eval-${seed}.json" --device cpu --cap 10 --seed "$seed"
done
python main.py evaluate-rollout --data "$prior/production/inputs/edges.npz" --checkpoint "$prior/production/artifacts/base.pt" --out native/jerber.json --device cpu --cap 16 --seed 23
python main.py evaluate-rollout --data "$prior/drug/chains.npz" --checkpoint "$prior/drug/b-19-inherit.pt" --out native/a549.json --device cpu --cap 10 --seed 19
python "$study/verify_native.py" --native native --write native/verification.json
```
