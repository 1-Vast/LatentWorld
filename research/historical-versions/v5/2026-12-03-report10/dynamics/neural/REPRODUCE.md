# 重现五种子神经对照

在十轮闭式对照之后附加这一实验，独立决定能否用一个共享非线性模型替代其完整基础动态。输入使用完全相同的旧表达面板、角色表及时间参考。种子、模型、训练次数和随机性约束见[训练前固定的协议](PROTOCOL.md)。

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/autodl-tmp/lcw_increment10_20261203
ARGS="--previous $P --source $P/source --runs $P/runs --core .. --linear ../results --out results"
python compare.py develop $ARGS
python compare.py evaluate $ARGS
tar czf neural.tar.gz results
python verify.py /path/to/frozen-runs.tar.gz neural.tar.gz verification.json
```

`--previous` 包含前期的 `experiment.py` 与 `increment.py`，`--core` 包含十轮闭式优化的 `study.py`，`--linear` 指其冻结结果目录。闭式预测只用于读取比较分数。训练端只计算神经路线，没有用同一折闭式端点作为监督标签。每个神经模型 2,160 个参数，两条路线都用 24 和 48 小时实测标签。开发输出包括每折实际选择的更新步数、候选检查点评分及所有权重。独立验证以 NumPy 权重前向传播重建实际留出预测；无需安装 PyTorch。
