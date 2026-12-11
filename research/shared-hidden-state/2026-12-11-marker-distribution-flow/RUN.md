# 授权服务器复算

研究目录为 /root/autodl-tmp/lcw_marker_distribution_flow_20261211。两份标记源表沿用切点年龄实验的预检路径。完整矩阵、各折归一化与投影、缓存粒子和完整预测均留在服务器。每份文件读入时校验固定的 SHA-256。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
S="$D/lcw_clock_cut_age_20261211/raw_preflight/verified"
cd "$D/lcw_marker_distribution_flow_20261211"
export PYTHONPATH="$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B fit.py "$S" runs/reproduce
diff -qr runs/final runs/reproduce
"$P" -B replay.py "$S" runs/reproduce > runs/reproduce_verification.json
cmp runs/final_verification.json runs/reproduce_verification.json
"$P" -B three_corners.py "$S" runs/corners_reproduce
diff -qr runs/corners runs/corners_reproduce
"$P" -B check_corners.py runs/corners_reproduce > runs/corners_reproduce_verification.json
cmp runs/corners_verification.json runs/corners_reproduce_verification.json
sha256sum -c --quiet runs/archive.sha256
~~~

拟合使用 CPU 双精度，NumPy 2.2.6、SciPy 1.15.3 和 PyTorch 2.14.1+cu130。主实验先保存完整物理预测，再由独立指数乘法按两个四分之一天的区间重建每个半日。联合封存对同一归档粒子重算分位读出及逐分支误差。

[主评分](scores.json) · [主复算与观测直达](verification.json) · [联合封存](three_corners_scores.json) · [联合复算](three_corners_verification.json) · [服务器文件指纹](archive.sha256)
