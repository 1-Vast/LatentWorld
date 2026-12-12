# 共享隐状态在虚拟细胞世界模型中的作用

2026 年 12 月 12 日

- [架构判断与历史证据](POSITION.md)记录四种共享、等价公式及反事实的可识别范围。
- [真实四臂分支检验](POSITION_RESULTS.md)比较完整递推、可观测推进和同监督直达。完整递推、可观测递推和直接岭回归的主分支差 RMSE 分别为 0.4640、0.4209、0.2216。清除或交换额外历史后，9 组首选均未改变。
- [实验前判据](POSITION_TRIAL.md)、[实现说明](POSITION_IMPLEMENTATION.md)、[复现与计算预算](POSITION_RUN.md)及[复核与勘误](POSITION_NOTES.md)给出背景与限制。
- [延迟暴露及浓度隔离](DOSE.md)记录药物间响应差的局部收益。[第三段反馈检验](RENEWAL.md)记录实测序列的结果及识别限制。[预训练对照](PRETRAIN.md)记录独立的表征实验。

四臂检验限于固定布局下的体外群体条件预测。这批文件包括报告、复算代码、汇总证据与散列。原始数据、完整预测和模型权重保存在实验服务器。封存文档仍引用原工作目录或历史档案。本目录的 [RNA 读出](source-snapshot/src/tasks/rna_prediction.py)、[命运读出](source-snapshot/src/tasks/lineage_fate.py)及[配对推进](source-snapshot/src/world/paired.py)是审计所用源码的副本。
