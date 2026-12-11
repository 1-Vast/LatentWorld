# 授权服务器复算

远程目录 `/root/autodl-tmp/lcw_recoverable_cut_20261211`。使用项目既有的心肌互斥细胞袋、Tabula Sapiens 静态协方差和 Cuomo/Jerber 边数据，三个输入均固定 SHA-256。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_recoverable_cut_20261211"
P=/root/miniconda3/bin/python
C="$D/lcw_aliquot_innovation_20261211/runs/cardiac/aliquots.npz"
G="$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz"
E="$D/lcw_corpora_20261204/large/temporal/edges.npz"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_rollout_supervision_20261211:$D/lcw_action_conditioned_distribution_flow_20261211:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
"$P" -B residual.py "$C" runs/reproduce
diff -qr runs/primary runs/reproduce
"$P" -B transfer.py "$E" "$G" "$C" runs/transfer_reproduce
diff -qr runs/transfer runs/transfer_reproduce
"$P" -B verify.py "$C" runs >runs/verify_reproduce.json
cmp runs/verification.json runs/verify_reproduce.json
sha256sum -c runs/archive.sha256
~~~

复核从保存状态重放两个独立 48 小时间隔、重算每次实测更新与同供体错换、逐阶段改写被封存的结果并重拟合，还复核了跨研究心肌评分。2,316 项校验最大差为 8.89×10⁻¹⁶。RNA 全量预测、中态、输入矩阵和权重均在授权服务器。[独立复算](verification.json) · [远程归档清单](archive.sha256)
