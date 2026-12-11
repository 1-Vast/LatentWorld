# 授权服务器复算

使用当前已授权服务器的 /root/autodl-tmp/lcw_query_shift_state_20261211。工作区归档所有原始表达和药效输入、拟合权重、逐折预测与技术读数，复算采用新目录。source_archive.py 是本仓库已有的身份配对脚本副本，其 SHA-256 见清单。 [身份配对源代码](../../time-and-dynamics/2026-12-10-route1-state12/action/run.py)

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_query_shift_state_20261211"
P=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_midpoint_diagnosis100_20261203/deps:$D/lcw_second_dynamics.iSPvq3sb/periodic/vendor:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
"$P" -B prepare.py inputs_reproduce
cmp inputs/CHLA9.npz inputs_reproduce/CHLA9.npz
cmp inputs/A673.npz inputs_reproduce/A673.npz
unset PYTHONPATH
"$P" -B shift.py inputs/CHLA9.npz runs/reproduce/CHLA9
"$P" -B shift.py inputs/A673.npz runs/reproduce/A673
diff -qr runs/primary runs/reproduce
"$P" -B verify.py runs/reproduce/{CHLA9,A673}
"$P" -B innovation.py runs/reproduce/{CHLA9,A673} > runs/innovation_reproduce.json
cmp runs/innovation.json runs/innovation_reproduce.json
mkdir -p runs/rank_reproduce
"$P" -B rank_audit.py inputs/CHLA9.npz runs/rank_reproduce/rank_audit.json
cmp runs/rank_audit.json runs/rank_reproduce/rank_audit.json
cmp runs/rank_audit.npz runs/rank_reproduce/rank_audit.npz
sha256sum -c runs/archive.sha256
~~~

[结果](REPORT.md) · [远程文件校验](archive.sha256)
