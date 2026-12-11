# 授权服务器复算

实验读取同一 CHLA-9 归档。主拟合和独立重拟合在 runs/primary 与 runs/refit，96 个文件内容一致。工作目录包含逐折模型、保存状态、技术重复、所有预测和训练侧验证。下面的命令在新目录复算。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_choice_conditioned_state_20261211"
P=/root/miniconda3/bin/python
S="$D/lcw_branch_predictive_flow_20261211/populations.npz"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B choice.py --panel "$S" --out runs/reproduce
diff -qr -x 'verified_direct_weights_*.npz' runs/primary runs/reproduce
"$P" -B technical.py --panel "$S" --result runs/reproduce > runs/technical_reproduce.json
cmp runs/technical.json runs/technical_reproduce.json
"$P" -B checkpoint_readout.py --panel "$S" --out runs/checkpoint_reproduce > runs/checkpoint_reproduce.json
cmp runs/checkpoint.json runs/checkpoint_reproduce.json
"$P" -B verify.py --panel "$S" --run runs/reproduce --out runs/verification_reproduce.json
sha256sum -c runs/archive.sha256
~~~

[实验协议](PROTOCOL.md) · [逐路径汇总](scores.json) · [跨孔区间](technical.json) · [固定单阶段读出](checkpoint.json) · [复算](verification.json) · [文件校验](archive.sha256)
