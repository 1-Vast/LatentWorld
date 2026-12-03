当提案在所有内部拟合上的输出改变量均小于 1e-11，记录 fallback 并实际比较该档预设全局收缩。方案选择和外层测试分两次调用。ROOT 为本次远端目录，PYTHONPATH 首项为同目录 framework（当前项目 src 的只读源码快照），随后依次为历史工作目录 functional_branch30、cvbranch30、etg20/tensor 及既有依赖路径。启动目录为 ROOT，BLAS 与 OMP 单线程。

1. python run100.py dev
2. sha256sum results/lock.json
3. python run100.py test --lock <上一步摘要>
4. python gate.py
5. python integration.py
6. python check.py
7. python external_test.py
8. python export_fit.py
9. python check_external.py
10. python round_report.py

所有完整外层预测、逐组评分、开发轨迹及拟合权重位于远端 results。

完整复跑脚本在服务器研究目录的 reproduce.sh；调用方式为 bash reproduce.sh 后接一个新的远端输出目录。它按顺序重跑上述步骤，再与原始锁和预测数组比对。该脚本的本地副本在 D:/cell/remote/lcw_core100_reproduce.sh。

## Stage 2 调用

全量重估的权重放在 results/deploy。药物功能实验使用 lung_common.pt 作为共同响应参照；实验性中态版本用于比较。IRIS 的 iris_mean.pt 实现同一训练集上的均值对照。输出为 64 基因 RNA 或一个汇合度效用。RNA 输出使用所附基因表及训练侧基底重编码为下一步状态。已知时长由原生转移维护；群体头在对应面板的实验时段拟合。

```python
bundle = torch.load(checkpoint, map_location="cpu")
first = FirstLeg(bundle["panel"], bundle["feature_names"], bundle["first_leg"])
response = ResponseHead.restore(bundle["head"])
state = first.start(experiment.world.initial_state(source),
                    baseline=parental_rna, features=tuple(source_gene_names))
state = first.advance(experiment, state, first_batch, "pretreatment")
state = response.advance(experiment, state, second_batch, "pretreatment",
                         schema=tuple(second_action_names))
prediction = state["response"]
```

experiment 为已构造的 ConditionedExperiment。first_batch 使用 first_protocol，second_batch 使用 protocol，两者都沿用项目的活性、掩码、事件及时间字段。source 表达按原生模型的基因表准备。肺癌的 parental_rna 同时按导出权重 feature_names 排列，使用与训练相同的 CCLE 表达单位；首段仅支持研究中的奥希替尼耐受方案，第二段按动作名称绑定到实际的固定剂量。IRIS 的初始 RNA 缺失，群体头仅以首段六项协议估计中态，baseline 传 None。IRIS 原生管线接口测试使用训练侧参考初始化，分支头独立计算预测。完整示例与形状检查见 integration.py。
