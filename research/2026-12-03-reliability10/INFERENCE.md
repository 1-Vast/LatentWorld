# 从群体 RNA 起点预测 24 和 48 小时

冻结模型适用于本研究的 Cuomo 人 iPSC 内胚层分化、同一表达处理方式和 64 个指定基因。给定起点，模型根据 RNA 估计它处于 D0 或 D1 的概率，并为两种起点各自推进状态。开环使用 24 小时转移两次。直接路线使用独立开发选择的 48 小时映射。同配置直接路线使用开环模型中的 48 小时映射。三条路线使用同一份起点表达和起始阶段后验。

## 运行随附样例

在含 forecast.py 的目录用 Python 和 NumPy 执行。

```bash
python forecast.py --model model/weights.npz --input model/example.npz --route open --out open-result.npz
python forecast.py --model model/weights.npz --input model/example.npz --route direct --out direct-result.npz
python forecast.py --model model/weights.npz --input model/example.npz --route same_direct --out same-direct-result.npz
```

输入 NPZ 只含 `source` 和 `genes`。`source` 形状为批量大小 × 64，每一行是一个实测群体在起点的表达。与训练面板相同，先按供体细胞系、培养、日期和建库板求伪 bulk；在作者发布的 11,231 个基因上按板做 log1p(CPM)，同一时点多板等权平均，再按 model/weights.npz 中 `genes` 的精确顺序取 64 维。每行减去该行的 64 基因均值，再除以同一行的总体标准差（ddof=0）。`genes` 是长度 64 的 Ensembl ID 字符串数组。不同培养条件的推广能力未经这次回放检验。[数据说明](sources/human/DATA.md)

输出的 `prediction` 形状为批量大小 × 输出时间点数 × 64。`elapsed_hours` 给出各预测相对起点的小时数，开环为 [24, 48]，直接为 [48]。`origin_probability` 的两列按 D0、D1 排列。`genes` 记录输出顺序。输出量纲与训练的群体表达标准化尺度相同。

## 核对结果

随包的 model/example.npz 是在固定外测列表中按轨迹 ID、起始阶段排序选取的第一条真实起点，预测结果未参与样例选择。model/expected.npz 包含完整开环及两种直接路线的样例输出、归档的 48 小时预测和起点后验。24 小时开环输出由冻结模型回放产生，训练归档直接存储的是三条路线各自的 48 小时输出。

```python
import numpy as np

with np.load("model/expected.npz") as expected:
    for route, filename in [("open", "open-result.npz"),
                            ("direct", "direct-result.npz"),
                            ("same_direct", "same-direct-result.npz")]:
        with np.load(filename) as result:
            np.testing.assert_allclose(result["prediction"], expected[route], atol=1e-9, rtol=0)
            np.testing.assert_allclose(result["prediction"][:, -1], expected[route+"_archive_48h"], atol=1e-9, rtol=0)
            np.testing.assert_allclose(result["origin_probability"], expected["origin_probability"], atol=1e-9, rtol=0)
```

若有完整源面板与训练归档，下列命令从归档参数打包同一模型，重新从实测面板挑选起点，检查 21、34、37 三场培养的全部 22 个窗口。参数 `--panel` 指向四时点 Cuomo 源 NPZ。`--fold` 指向含 base.npz、open.npz、direct.npz、freeze.json 和 results.npz 的确切折。研究目录中的 forecast.py 和 verify_forecast.py 应放在一起。

```bash
python verify_forecast.py --fold runs/cuomo/fresh --panel source/cuomo.npz --bundle model
```

model/replay.json 记录源文件及三个二进制发布文件的 SHA-256、样例标识、全部窗口的阶段构成，以及推理对归档 48 小时预测和阶段后验的最大绝对差。推理脚本仅读取权重和起点文件；完整源面板和留出归档由回放核验程序读取。

服务器归档中两个候选起点各有 11 个实测窗口。全部 22 窗的开环、独立直达、同配置直达与归档的最大绝对差依次为 1.11×10⁻¹⁵、8.88×10⁻¹⁶、1.33×10⁻¹⁵，阶段后验为 1.44×10⁻¹⁵。Windows 上核对了发布包的三个二进制文件哈希，并用上面的 CLI 独立运行 expt_21/dixh_2 的 24 h 实测起点。三条路线在该样例上与归档 48 h 输出的最大绝对差均不超过 1.34×10⁻¹⁵。
