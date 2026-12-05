# 复算入口

在授权服务器目录 `/root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/laws/` 运行。Python运行环境为 `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python`。取用作者工作簿时脚本会加入已存档的openpyxl路径。每项分析的训练、权重、完整预测与原始Excel均在该目录或原始只读数据目录。实验使用CPU。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
"$p" experiment.py locked
"$p" experiment.py replay
"$p" experiment.py poison overwrite
"$p" score.py
"$p" observation.py
"$p" wash.py prepare
"$p" wash.py wash-locked
"$p" wash.py wash-replay
"$p" wash.py wash-poison poison
"$p" wash.py score
```

第一项读取旧研究的 `lcw_culture30_20261203.n3DUWt/rows.csv` 和 `lcw_origin30_20261203.yUxdyC/{trajectories.npz,inputs.json,panel.json}`，重新以物理孔、给药时钟和原始计数计算输入与结果。作者发布的处理后Excel由其固定Git提交读取，每个文件在解析前均核验Git blob哈希；外网访问慢时可从同一提交的Git归档恢复到 `authors/`，使用相同校验。验收材料分别为 [动力学数值核验](verify.json)、[作者处理后曲线](observation.json) 和[独立浓度板](wash-scores.json)。

文献登记对死亡测量论文的作者署名做过一次更正，归档的初始哈希保持原值。[更正后的署名记录](PRIOR.md) · [更正记录的哈希](citation-correction.sha256)
