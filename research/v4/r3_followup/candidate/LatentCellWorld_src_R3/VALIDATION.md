# 本轮核心增量验证

日期：2026-11-30。实际测试命令：python LatentCellWorld_src_R3/validate.py。

- 48 项本地测试通过。日志：validation/tests.log。
- 环境：Python 3.12.14，NumPy 2.3.5，SciPy 1.17.0，CPU。
- 工程门槛：passed。详细回执：validation/engineering_decision.json。
- 独立矩、隐藏值隔离、缺失面板坐标身份、图边界与置换、nuisance rank、指标估计器、支持域和证据门槛均有直接测试。
- mmap 释放在当前 Linux 环境验证；没有在 Windows 重现原 v5 Archive 的 80/1 回归。
- 原 v5 src 和原实验代码未在本轮提供，原 81 项测试没有重新运行。
- 无 CUDA/BF16、新 Transformer 或真实数据机制训练。

core_demo 的同均值不同异质性例子：mean RMSE=0，Energy V=0.8。它说明平均误差不能覆盖完整分布差异，不是生物预测基准。

research 包的 39 项测试另计；合计 87 项新增测试。不能将新增测试数与旧 81 项相加为“原工程全部通过”。
