# R21–35 · 在原服务器复现

训练环境为 Python 3.10.8、NumPy 1.26.4、SciPy 1.11.4、h5py 3.10.0。路径以本研究目录为当前工作目录。使用新目录可保留原归档。完整重跑需要该服务器已有的上轮只读数据、固定实现和原始矩阵。

```bash
source_dir=/root/autodl-tmp/lcw_follow50_20261203/transition
replay_dir=$(mktemp -d /root/autodl-tmp/lcw_transition_replay_XXXXXX)
cp "$source_dir"/*.py "$replay_dir/"
cd "$replay_dir"
export PYTHONPATH=/root/autodl-tmp/lcw_three_tests_20261202a/deps:/root/autodl-tmp/lcw_server_rollout_20261201/deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run.py fixed repeat fold0 fold1 fold2 fold3 fold4
python challenge.py literal
python challenge.py rep1
python challenge.py rep2
python rawcheck.py
python external_switch.py
python assess.py
python paired_diagnostics.py
python poison_check.py
```

- `study.py` 固定上一轮的状态依赖转移，自当前训练药重新拟合其固定结构，定义新校准和 R21–35。被继承的上轮实现保存在 `/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK/experiment.py`，需要同目录的 data.npz、weights.npz（只读取固定结构参数）、halves.npz、switch.npz 等既有聚合归档。输入来源的具体使用由代码和原实验目录说明界定。
- `rawcheck.py` 回读 `/root/autodl-tmp/datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad`，按实验元数据对齐原计数。独立 A375 面板来自 `/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug/panel.npz`。
- `fixed` 保留前一轮历史划分，`repeat` 使用该历史划分并限制拟合开发端为单重复；`fold0` 至 `fold4` 各自有独立内层开发药；`crossed` 再分别整重复同时留出。各目录的 `lock.json` 保存所有轮次的配置、独立开发分量、是否接受和训练孔索引。相应的 `development.npz` 保存 15 轮开发全量预测，`test.npz` 保存留出预测、索引和中态替换结果；`weights.npz` 与 `direct-weights.npz` 为模型权重。`literal-direct.npz` 另外保存原 10 候选强基线的权重和预测。
- `assess.py` 复算每轮开发指标、留出 endpoint、严格同板结果和逐药区间；`paired_diagnostics.py` 按确有同药同剂量异重复搭档的路径复算；`poison_check.py` 将所有未用于历史训练/选择的 1,071 孔标签及分半读数置 NaN，重新训练选择，核对独立结果。主要结论来自预先指定的 15 个候选和直接核岭。重复数与新设计数分别记录。
- `prereg.sha256` 固定主协议及三个主实现。额外挑战最初的代码将原 10 候选直达的时长核多乘了剂量相似度；与原源码逐项比较后更正，只重算这项复刻对照。`archive/challenge-initial.py` 恢复更正前的字节，并与 `challenges.sha256` 中当时的指纹一致。`challenges-final.sha256` 固定最终挑战源码、旧副本及协议。15 轮主计算及主直达不受该项更正影响。
- `MANIFEST.json` 保存服务器本目录中的脚本、协议、权重、预测和指标文件的 SHA-256 与字节数。传输报告时可只取 .md、summary.json、matched-replicate.json、external-switch.json、verification.json、poison-check.json；完整测量与预测无需传离服务器。
