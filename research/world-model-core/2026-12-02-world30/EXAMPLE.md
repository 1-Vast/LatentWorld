# 用一份留出的起点 RNA 推演

研究样例封装第 0 个外折的两步模型和一份来自该折留出克隆的实测 D2 输入。输入 `origin.npz` 的 `origin` 形状为 `[群体数, 128]`，`genes` 为有序基因名称。原始数据按细胞对作者的归一化计数取 `log1p`，再按克隆、阶段和培养臂求均值。128 个基因按独立的 2,079 个克隆的 D2 表达选取。数字单位、基因顺序和培养日程均应与训练面板一致。[冻结基因面板](../../state-prediction/2026-12-02-stage3-evidence/prepare.py) · [表达变换](../2026-12-02-three-tests/larry_panel.py)

在本研究目录使用 Python 3.10+ 和 NumPy 运行。两条培养臂可在权重的 `arms` 数组中查到。下面从同一个 D2 起点沿第 0 臂推进两段各 48 小时，得到该臂 D6 的 128 维 RNA 预测。将 `--arm` 改为 `1` 可获得另一条路径。

```bash
python clone/world.py --weights example/weights.npz --input example/origin.npz --arm 0 --hours 48 48 --out forecast.npz
```

使用以下命令与单独保存的预期输出核对。

```bash
python -c "import numpy as np; a=np.load('forecast.npz'); e=np.load('example/expected.npz'); np.testing.assert_array_equal(a['genes'],e['genes']); np.testing.assert_allclose(a['prediction'],e['d6'][:,0],rtol=1e-10,atol=1e-10); print(a['prediction'].shape,a['hour'],a['arm'])"
```

服务器复核使用原始完整面板重建了全部留出折。在 Windows 上使用下载的同一权重、起点和预期数组，另行从命令行执行两个培养臂各自的一步和两步，4 次预测的最大逐基因绝对差为 `4.45e-16` 以下。权重包为 17,374 字节，SHA-256 为 `75010aa4f664d4d4666ccc6bce123bdaf707fa88b6be86ccaea9db0e63d30337`。[独立留出回放](clone-verification.json)

调用 `--hours 48` 可取得 D4 的 RNA；程序内部 `initial_state → step → step → decode` 在两段间直接交接隐状态。样例的两条培养臂均在第一段开始时确定，支持原面板内的持续培养。权重来自一次留出验证折；输入其他组织、其他时长或在 D4 改换培养臂需要新的训练与验证。[冻结协议](clone/PROTOCOL.md)
