# 授权服务器复算

工作目录 `/root/autodl-tmp/lcw_hartmann_blockade_20261211`。四个公开作者归档和完整原始矩阵在服务器。各折状态、预测、基因、生成元参数、补充观测和计分均同时保存。输入核对的是 [固定 GitHub 数据提交](https://github.com/Legewie-Lab/TGFb_DDFFL/tree/f4cf5713ef3459ad92b858b500a8b89dbacb3df2/Inhibitor_treatment)。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_hartmann_blockade_20261211"
P=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
"$P" -B parse.py source runs/source_reproduce
diff -qr runs/input runs/source_reproduce
"$P" -B fit.py runs/source_reproduce/counts.npz runs/reproduce
diff -qr runs/main runs/reproduce
"$P" -B verify.py runs/reproduce > runs/verification_reproduce.json
cmp runs/verification.json runs/verification_reproduce.json
sha256sum -c runs/archive.sha256
~~~

独立复核用半小时间隔矩阵的幂重新计算缓存态、真实分支和 RNA 变化，核验了低维残差基底的正交性、时钟构造与按文库删除的敏感性。446 项检查最大差为 **3.38×10⁻¹⁵**。两个建模目录逐文件一致。[核验回执](verification.json) · [服务器归档指纹](archive.sha256)
