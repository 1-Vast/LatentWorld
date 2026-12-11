# 在授权服务器复算

本轮根目录为 `/root/autodl-tmp/lcw_branch_predictive_flow_20261211`。以下命令在服务器的实验目录运行。复现实验可用另一个空目录，复制本包 Python 源码，以及两个历史入口 [CHLA transfer.py](../2026-12-10-lineage-action-transfer/transfer.py) 和 [EKAR prepare.py](../2026-12-10-ekar-branch/prepare.py)。Python 使用 NumPy、SciPy、pandas、pyreadr 与 PyTorch。CHLA 的父模型推理用了已授权 GPU，其余小型模型按代码指定的精度和线程运行。

```bash
set -euo pipefail
D=/root/autodl-tmp
PY=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_stage1b_twenty_20261210/native:$D/lcw_midpoint_diagnosis100_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"

"$PY" -B rebuild_chla.py --legacy transfer.py --out populations.npz
"$PY" -B run.py --panel populations.npz --legacy transfer.py --out chla
"$PY" -B verify_chla.py --panel populations.npz --run chla
"$PY" -B stability.py --panel populations.npz --run chla --out stability
```

EKAR 的 `SourceData.zip` 为 Figshare 固定版本中的文件 51219458。本轮从官方地址按区间流式写入远程，合并后校验全文件 MD5，再从三个工作簿重建两种剂量面板。实验根中已有校验过的 `ekar_source/SourceData.zip`。新目录可复用这一文件或从同一公开来源重新下载。[Figshare 数据](https://doi.org/10.6084/m9.figshare.27047617.v1)

```bash
echo '563a3480e52b3a4c83b026d9712a7976  ekar_source/SourceData.zip' | md5sum -c
"$PY" -B prepare.py --archive ekar_source/SourceData.zip --out ekar_source/panel
"$PY" -B ekar_flow.py --panels ekar_source/panel --out ekar
"$PY" -B verify_ekar.py --panels ekar_source/panel --run ekar
"$PY" -B ekar_support.py --panels ekar_source/panel --run ekar --out support
"$PY" -B ekar_reach.py --run ekar --out reachable_summary.json
"$PY" -B ekar_response_metric.py --panels ekar_source/panel --run ekar --out response
"$PY" -B verify_ekar.py --panels ekar_source/panel --run response
"$PY" -B ekar_reach.py --run response --out response_reachable.json
"$PY" -B merge_states.py --run response --out merged
```

主要远程输出及本地小型镜像如下。程序生成的折权重、逐细胞双臂完整预测、每谱系每药功能响应与 RNA 预测均可从远程档案逐项定位。合并和可达界都是冻结预测后的诊断，后者使用了未来真值，无法用于部署评分。

| 远程路径 | 本地结果 |
|---|---|
| `chla/summary.json`、`chla/verification.json`、`stability/summary.json` | [CHLA 汇总](chla_summary.json) · [独立复算](chla_verification.json) · [稳定性](stability_summary.json) |
| `ekar/summary.json`、`ekar/verification.json`、`support/summary.json` | [EKAR 汇总](ekar_summary.json) · [独立复算](ekar_verification.json) · [留出层与直达](support_summary.json) |
| `response/summary.json`、`response/verification.json`、`response_reachable.json`、`merged/summary.json` | [响应度量](response_summary.json) · [重放](response_verification.json) · [可达界](response_reachable.json) · [合并](merge_summary.json) |
| `populations.rebuild.json`、`ekar_source/panel/source.json` | [CHLA 数据](populations.rebuild.json) · [EKAR 数据](ekar_source_receipt.json) |

CHLA 独立复算以实际训练折的冻结模型重算场、读出、置换及后续 RNA。EKAR 独立复算从工作簿生成的面板恢复细胞、孔、日期、标签和两日分位差，再用半小时一步的递推重放完整预测。两类核验定位到已生成的参数与读出，未独立重新采集实验或复现显微图处理。[远程档案](archive_manifest.json)
