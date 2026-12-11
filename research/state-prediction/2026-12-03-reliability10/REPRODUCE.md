# 数据、训练、评分与推理复现

服务器工作目录为 `/root/autodl-tmp/lcw_reliability10_20261203`。实测数据在其 `source` 目录。研究分支上一版为 [42afbd0 的归档](https://github.com/1-Vast/LatentWorld/tree/42afbd0cdec8cb2833d0e9372d65147d21148919)；本研究使用该版本的 src.world.physical_time.StageClock、2026-12-02-latent-time10/main/model.py、原先固定的 Cuomo 基因顺序和 2026-12-03-horizon10/transition.py。发布的 [冻结包](frozen-runs.tar.gz) 包含每个训练折的角色、开发阶段全部预测、测试预测/实测终点、训练噪声、冻结模型及两次测试集开封前的选择指纹。汇总表可直接从包内数组计算。完整表达矩阵按各原始研究的入口获取。

| source 下的输入文件 | SHA-256 | 来源及准备 |
|---|---|---|
| cuomo.npz | a55d053431b5a216060081327b0f499bd0c1150a8ffd12fdeab394711fda3181 | [人内胚层，使用四天版 cuomo-all-plates.npz](sources/human/DATA.md) |
| muscle.npz | 3e8447543b3a6e697bb3a5d9fa71b16252da5c12829714c9070d7e0c2303b722 | [C2C12，使用 muscle_5study_0_24_48_rank.npz](sources/muscle/README.md) |
| adipose.npz | 6937bbfb4e83cdbedad668c25eb437803b0513250c73a2d05932685bd164863d | [人脂肪诱导，使用四研究版 human_adipogenesis.npz](sources/culture/README.md) |

服务器本次使用 Python 3.10.8、NumPy 1.26.4、PyTorch 2.5.1+cu121、SciPy 1.14.1，训练在 CPU 双精度下完成。下列命令从本研究目录运行，环境需能导入项目的 StageClock 及上述依赖。汇总复算和打包的推理示例只需 Python 与 NumPy。

```sh
mkdir -p archived
tar -xzf frozen-runs.tar.gz -C archived
python summarize.py archived sources/human/coverage-by-trajectory.tsv summary-rebuilt
# 原始生成平台上也可逐条检查开发冻结指纹
(cd archived && sha256sum -c freeze-before-score.txt && sha256sum -c adipose-freeze-before-score.txt)
```

若已有三个源 NPZ，可从其逐条核对角色、基因筛选、实测窗口及各路径误差。以下命令中的 source 为存放按表命名的三个文件的目录。脚本读取真实中态重启和其他诊断数组时会按不同推理条件分别计分。

```sh
for d in runs runs-hash; do
  python audit.py --run "archived/$d" --input-root source --out "$d-audit-rebuilt.json"
  python noisecheck.py --run "archived/$d" --input-root source --out "$d-noise-rebuilt.json"
  OPENBLAS_NUM_THREADS=1 python eiv.py --run "archived/$d" --input-root source --out "$d-eiv-rebuilt.json"
done
python changecheck.py --input source/cuomo.npz --features archived/runs/cuomo/fresh/freeze.json --out changecheck-rebuilt.json
python verify_forecast.py --fold archived/runs/cuomo/fresh --panel source/cuomo.npz --bundle exported-model
```

从头训练时把每种面板的拟合、开发阶段先全部完成，然后执行冻结评分。同一生物单位只在一个外测折计分。下列路径以本研究目录位于研究分支内为前提。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
repo=$(cd ../.. && pwd)
for phase in develop evaluate; do
  for study in cuomo muscle adipose; do
    panels="temporal hash"
    if [ "$study" = cuomo ]; then panels=temporal; fi
    for panel in $panels; do
      dst=runs
      if [ "$panel" = hash ]; then dst=runs-hash; fi
      python experiment.py "$phase" --study "$study" --features "$panel" \
        --core "$repo" --previous "$repo/research/2026-12-02-latent-time10/main" \
        --horizon "$repo/research/2026-12-03-horizon10" --panel "source/$study.npz" --out "rerun/$dst"
    done
  done
done
python verify_retrain.py archived rerun retraining-rebuilt.json
```

服务器两次全流程拟合的 114 个 NPZ、1,919 个数组、38 个 JSON 均相同；浮点最大差为 0。不同数值库或平台可能产生舍入误差；跨平台发布模型的示例与对照容差见[推理回放](INFERENCE.md)。本轮归档 tar.gz 的 SHA-256 为 `289890dad77b671812e49218513de7368066998d3b43d94aac3a6ee6e13f3ba9`。[训练回放指纹](retraining.json)
