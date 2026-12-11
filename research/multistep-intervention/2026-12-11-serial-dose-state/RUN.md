# 服务器复算

在授权服务器目录 `/root/autodl-tmp/lcw_serial_dose_state_20261211` 执行。数据、完整预测、选择记录和训练权重都在此目录或已登记的源目录。缺失的条件工作簿写入本次独立目录，从固定作者提交读取并核对 Git blob 与字节数。既有源文件保持原样。

```sh
D=/root/autodl-tmp
SRC="$D/lcw_culture30_20261203.n3DUWt/howard"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p clock-source
"$PY" -B fetch_clocks.py "$SRC" clock-source
"$PY" -B prepare.py "$SRC" --clock-source clock-source --out panels
"$PY" -B serial_flow.py --dataset panels/howard_trajectories.npz --manifest panels/manifest.json --out runs/frozen
"$PY" -B verify_source.py --source "$SRC" --panels panels --run runs/frozen --out source_verification.json
"$PY" -B branch_fit.py --dataset panels/howard_trajectories.npz --manifest panels/manifest.json \
  --prior runs/frozen/summary.json --out runs/branch
"$PY" -B verify_serial.py --data panels/howard_trajectories.npz --run runs/branch --out branch_verification.json
```

只拉取用于复核的覆盖回执和汇总指标。测试每孔及两个计划的完整预测均在远端 `runs/frozen/predictions.json`。模型在读取两张序贯板的终点前完成六张间隔训练板的留一选择。见[数据来源和真实时钟](DATA_PROTOCOL.md)及[事前冻结的对照](FLOW_PROTOCOL.md)。
