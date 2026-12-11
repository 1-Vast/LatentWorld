# 数据、代码和重跑

原始大数据、逐项预测、训练权重及中态场景都在授权服务器。这个研究包提供运行代码、冻结协议、聚合结果和核验回执。各任务的训练标签、观察输入、可用设备及来源划分以对应协议为准。供体、谱系和患者均以来源身份切分。一个来源产生多个动作、两条验证方向或多次技术读数时，仍只算一个生物来源。

| 研究线 | 服务器根目录 | 协议与核验 |
|---|---|---|
| 可替换的功能坐标、探针测量及保护措施 | /root/autodl-tmp/lcw_cv_teststate50.6KTN0Akb | [原试验](cv/REPORT.md)、[测量误差与第三来源](cv/SUPPORT.md) |
| 真实中态更新轨迹先验 | /root/autodl-tmp/lcw_crossfield50_robot.ZvEtnqFK | [运行顺序与额外 15 克隆](robot/REPORT.md) |
| 独立铺板、两种决策损失与机制交换 | /root/autodl-tmp/lcw_crossfield50_nlp.F7TKfkmP | [双板验证](nlp/REPORT.md)、[重放脚本](nlp/replay.sh) |
| 跨动作读出、误差来源和交叉审查 | /root/autodl-tmp/lcw_crossfield50.IxYJUeap | [边图实验](integration/REPORT.md)、[异首选的独立复核](AUDIT.md) |
| 固定两个功能探针预算的信息价值 | /root/autodl-tmp/lcw_crossfield50_value.A34jaYrY | [冻结设计、运行命令与独立核验](integration/value/REPORT.md) |

在一个新服务器目录复制 integration 的 Python 文件。CHLA-9 与 A673 的群体起点、实测中态、三次功能读数和动作身份分别取自原始研究的解析归档 /root/autodl-tmp/lcw_branch_native_functional_20261204a。PDO-input.npz 可从上表第四行复制，或根据下列命令从已发表的来源重建。PDO 图中的功能与传代 RNA 仅按患者和培养环境对应；A673 沿用研究归档的来源功能归一化尺度，解释阈值及绝对量级时需保留该约定。

~~~bash
P=/root/autodl-tmp
PY="$P/latentcellworld_validation_20261130/mirror/venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$P/lcw_three_tests_20261202a/deps-official:$P/lcw_server_rollout_20261201/deps:$P/lcw_functional_branch30_20261203/deps:$P/lcw_midpoint_diagnosis100_20261203/deps:$P/lcw_menu50_20261203.uE2PHH/deps" /root/miniconda3/bin/python prepare_pdo.py
"$PY" paired_menu.py primary
"$PY" score_menu.py primary summary.json
"$PY" paired_menu.py replay
"$PY" verify.py primary --replay replay
~~~

这些命令复算 37 个外折，以及数值恒等式、按真实来源分组的遗憾和药效差、技术读数交叉替换，另做留出标签污染检查。[数据准备](integration/prepare_pdo.py) · [原始实现](integration/paired_menu.py) · [独立验算](integration/verify.py)
