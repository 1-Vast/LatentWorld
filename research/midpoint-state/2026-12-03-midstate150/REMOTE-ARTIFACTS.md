# 服务器产物与重放

训练、验证、完整逐样本预测、下载的大型文件和检查点均保存在授权服务器。下表给出目录及可定位的产物；本地实验目录含研究源码、汇总、轻量复算回执。代码运行环境为 `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python`。访问凭据不属于研究归档。

本次整合报告的服务器镜像位于 `/root/autodl-tmp/lcw_midstate150_20261203/report-package/2026-12-03-midstate150/REPORT.md`，同目录的 `delivery.json` 记录训练比较计数、工作区文档链接检查及关键文件字节指纹。历史报告链接按本地项目仓库目录解析。报告镜像之外的原始结果保存在各自实验目录。[交付复核](delivery.json)

| 服务器绝对路径 | 内容 | 复查入口 |
|---|---|---|
| `/root/autodl-tmp/lcw_midstate150_core_20261203` | 75 项 RNA/分支训练、权重、实测中态交叉拟合、肺癌六线功能菜单，含新编码器的桥接 | [核心报告与重放](core/REPORT.md) · [新权重衔接](core/INTEGRATION.md) |
| `/root/autodl-tmp/lcw_midstate150_20261203/episode/extension50` | 第 151–200 轮、同预算直达、校正方向分析、接入最终新编码器的全六线双步预测 | [逐步新增 50 次](extension50/REPORT.md) |
| `/root/autodl-tmp/lcw_midstate150_functional_20261203` | 75 项功能训练，Howard 与 Yang 逐孔/逐窗数据、合成运算、近似公共子空间、仿真及独立复核 | [重放命令](functional/REPLAY.md) · [修正及实测作用层级](functional/INTERSECTION-RESULTS.md) |
| `/root/autodl-tmp/lcw_midstate150_20261203` | 本次原生核心存档 `core.tgz`、冻结配置与脚本；`run/`、`continued/`、`selected/` 为短阶段、延时训练、开发组选择的各模型；`final-eval/drug/` 和 `final-eval/forks/` 为监督适配及逐个预测 | [训练入口](pretrain/native.py) · [选择规则](pretrain/budget.py) · [独立核验](pretrain/evaluate_run.py) |
| 同上目录下的 `factorial/` | 同一短预算下补齐只用 ATAC 辅助或只用阶段监督的两个检查点、自然历史适配与两个论文面板的全预测 | [四格消融协议](pretrain/FACTORIAL.md) |
| `/root/autodl-tmp/lcw_paperbench150_20261203.6sLEtB` | 两个 Wei 等论文面板、PBMC 原始计数、交叉确认的输入基因、作者与项目基线及新 PBMC 预测 | [论文对照协议](benchmark/PROTOCOL.md) |
| `/root/autodl-tmp/lcw_midstate150_tahoe2025_20261204` | Tahoe-100M 真实原始单细胞切片、同板载体、完整矩形和冻结后增加测量深度的评分 | [原始研究对照](primary2025/REPORT.md) |
| `/root/autodl-tmp/lcw_midstate150_20261203/external-fork` | Whiting 等独立培养瓶源表、前后组成、48 次起点交换与全剂量对预测 | [独立实验](external-fork/REPORT.md) |
| `/root/autodl-tmp/lcw_multistream_20261203/fusion` | 本次从头训练使用的既有公开基因输入、源细胞、分层与元数据，无外部药物终点参与表征选择 | [来源、划分](PROTOCOL.md) |
| `/root/autodl-tmp/lcw_multistream_20261203/reuse/data/mouse.npz` | 原始刺激与重新极化表达档案，用于共享第一动作后的真实双分支推演 | [两步训练和对照](pretrain/forks.py) |
| `/root/autodl-tmp/lcw_origin_information50_20261203`、`/root/autodl-tmp/lcw_menu50_20261203.uE2PHH` | 两项配套研究的独立来源与菜单结果 | [有来源记录的汇总](evidence/companion.json) |
| `/root/autodl-tmp/lcw_switch50_20261203.eNV2CA/math50`、`/root/autodl-tmp/lcw_stage2_amplitude50_20261204` | Stage 2 符号不确定性、改选校准与 A673 方向可达性；本次交叉验证完整预测在主要实验的 `evidence/switch-readout-arrays.npz` | [交叉验证报告](evidence/STAGE2.md) |

在服务器原生模型实验根目录，已经生成的权重和预测可用以下只读核验（重新生成汇总 JSON）重放。核验将当前输出数组与对应的实测终点、可见的载体群体或双分支结果对齐。可见性试验另外将一折所有留出未来替换后重新拟合并核对部署预测。

```bash
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
B=/root/autodl-tmp/lcw_paperbench150_20261203.6sLEtB
cd /root/autodl-tmp/lcw_midstate150_20261203
"$P" evaluate_run.py --run selected --out final-eval --benchmark "$B" --verify-only
"$P" visibility.py --run selected --scored final-eval --bench "$B" --out final-visibility.json
"$P" collect.py
```

GPU 墙钟按两个主要预训练阶段的记录相加。训练样本数按训练来源内的不重复细胞统计，同一细胞被反复抽入小批次另计。重新优化的两臂共用一块卡；每个模型的计时都包含在合计墙钟内。同一来源的多个药物、时间、重复划分和种子不能算独立生物来源。
