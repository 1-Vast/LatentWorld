# 授权服务器复跑

原始输入和完整逐窗输出保存在同一服务器。项目使用的两个 Python 环境分别提供支持本机 GPU 的 PyTorch 和用于矩阵指数复核的 SciPy。以下命令在服务器上的实验源码目录执行。示例写入新的输出目录。

```bash
set -eu
SRC=/root/autodl-tmp/lcw_rna_pretrain_dynamics_20261210
D=/root/autodl-tmp
CORE="$D/lcw_stage1b_twenty_20261210/native"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$CORE:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
E="$D/lcw_corpora_20261204/large/temporal/edges.npz"
STATIC="$D/lcw_corpora_20261204/pilot/static"
P="$D/lcw_state_law.6orkOt2q"
OUT=$(mktemp -d "$D/lcw_rna_replay.XXXXXXXX")
cd "$SRC"
for arm in pretrained initial; do
  case "$arm" in pretrained) parent=tabula;; initial) parent=random;; esac
  "$PY" -B rna_flow.py --edges "$E" --parent "$P/$parent-parent.pt" --out "$OUT/$arm" --device cuda
  "$PY" -B verify.py --edges "$E" --parent "$P/$parent-parent.pt" --out "$OUT/$arm" --device cuda
  "$PY" -B sparse_clock.py --edges "$OUT/$arm/edges.npz" --out "$OUT/$arm/clock"
  "$PY" -B verify_clock.py --edges "$OUT/$arm/edges.npz" --out "$OUT/$arm/clock"
done
A="$OUT/pretrained/edges.npz"
for prog in joint_state.py verify_joint.py; do
  "$PY" -B "$prog" --edges "$A" --static "$STATIC" --parent "$P/tabula-parent.pt" --out "$OUT/joint" --device cuda
done
"$PY" -B probe_future.py --pred "$OUT/joint/predictions.npz" --edges "$A" --out "$OUT/joint"
for prog in capacity.py verify_capacity.py; do
  "$PY" -B "$prog" --edges "$A" --joint "$OUT/joint" --out "$OUT/capacity"
done
for prog in observe.py verify_observe.py; do
  "$PY" -B "$prog" --edges "$A" --joint "$OUT/joint" --capacity "$OUT/capacity" --out "$OUT/obs"
done
export PYTHONPATH="$SRC:$PYTHONPATH"
for prog in panel_control.py verify_panel_control.py; do
  "$PY" -B "$SRC/panel_code/$prog" --edges "$A" --joint "$OUT/joint" --capacity "$OUT/capacity" \
    --catalog "$D/lcw_corpora_20261204/catalog/genes.tsv" --out "$OUT/panel_control"
done
```

另行复跑原生基线，用同一组环境变量和上面的新输出目录。

```bash
cd "$CORE"
mkdir -p "$OUT/native"
"$PY" -B main.py fit-transition --data "$E" --parent "$P/tabula-parent.pt" \
  --out "$OUT/native/base.pt" --horizon 2 --steps 300 --batch 8 --cap 64 --eval-every 50 --device cuda
"$PY" -B main.py evaluate-rollout --checkpoint "$OUT/native/base.pt" --data "$E" \
  --out "$OUT/native/test.json" --cap 64 --device cuda
```

本地保存的摘要按实验臂添加名称前缀，服务器每个输出目录中的 `summary.json` 与对应本地摘要内容一致。训练数据、模型权重和完整预测均从服务器路径读取。

原始服务器的 `panel_code/` 保留面板归因实验的 `panel_control.py`、`verify_panel_control.py` 和扩充了面板选择参数的 `observe.py`。本地研究包将这三个文件与其他源码并列保存。
