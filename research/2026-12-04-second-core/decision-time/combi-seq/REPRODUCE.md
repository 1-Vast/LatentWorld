# 服务器复算

原始数据和计算使用授权服务器目录 `/root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/drug-combiseq`。主目录中的 `tree.json` 固定作者分析仓库提交，`pmc.xml` 和 `source-files.json` 记录原始文件版本。正式基因词表来自服务器已核验的 `/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz` 中的 `genes`。按下列顺序复算，运行于现有研究目录。

```bash
cd /root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/drug-combiseq
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export PYTHONPATH=/root/autodl-tmp/lcw_functional_branch30_20261203/deps
export OPENBLAS_NUM_THREADS=2
"$PY" prepare.py
"$PY" rna.py fit
"$PY" rna.py replay
"$PY" rna.py poison
"$PY" score.py fit
"$PY" both.py
"$PY" readout.py
"$PY" verify.py
"$PY" calibration.py
"$PY" calibration_check.py
```

`fit/forecast.npz` 保存所有实际药对的候选 RNA 预测，`fit/functional-predictions.npz` 对应实体药效。复算条目中的 `functional` 数组为固定形状，未涉及该成分的位置以零填充；数组元素不能通报为独立药对数。严格双成分留出状态与 Diaz 残差对照分别位于 `two-ingredient-forecast.npz`、`calibration-forecasts.npz`。

