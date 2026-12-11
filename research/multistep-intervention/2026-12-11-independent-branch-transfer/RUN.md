# 授权服务器复算

本轮目录为 `/root/autodl-tmp/lcw_independent_branch_transfer_20261211`。训练、推理、原始单细胞表、缓存状态、逐对象预测及权重均在服务器。本地研究包保存脚本、协议、计分摘要、数据来源和文件校验清单。数值运算采用 NumPy、SciPy 和单线程 BLAS，最小机制无需 GPU。[本轮结论](REPORT.md)

~~~bash
cd /root/autodl-tmp/lcw_independent_branch_transfer_20261211
D=/root/autodl-tmp
WM="$D/lcw_clonal_rna_branch_flow_20261211"
PREV="$D/lcw_replicated_transition_20261211"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PY" -B source.py --raw raw/sumseq --out panels/sumseq.npz
"$PY" -B sum_flow.py --panel panels/sumseq.npz --out runs/sum
"$PY" -B sum_verify.py --panel panels/sumseq.npz --run runs/sum --out runs/sum/verification.json
"$PY" -B sum_quotient.py --panel panels/sumseq.npz --out runs/sum_quotient
"$PY" -B sum_veto.py --run runs/sum_quotient --out runs/sum_veto
"$PY" -B sum_update.py --panel panels/sumseq.npz --out runs/sum_update
"$PY" -B sum_alignment.py --panel panels/sumseq.npz --run runs/sum --out runs/alignment
"$PY" -B readout_audit.py --run runs/sum --out runs/readout
"$PY" -B cdf_replay.py --panel panels/sumseq.npz --run runs/sum --out runs/cdf_replay
"$PY" -B wm_split.py --cells "$WM/CELLS" --run "$PREV/runs/clone" --distribution "$PREV/runs/clone_distribution" --out runs/wm_split
"$PY" -B wm_change.py --cells "$WM/CELLS" --run "$PREV/runs/clone" --distribution "$PREV/runs/clone_distribution" --split runs/wm_split --out runs/wm_change
~~~

SUM-seq 两张图表锁定作者 Git 提交及文件 blob。服务器首次直连 EMBL 超时，使用 Git 智能 HTTP 将同一公开 pack 流式转交服务器，再以 Git 对象哈希和提交复核。裸仓库现已存在；复算可直接读取。本次处理没有下载受控全基因 FASTQ。WM989 使用上一轮训练克隆留出折及原始计数，完整依赖见清单。[数据准备及文件身份](SOURCE.md) · [上轮复跑记录](../2026-12-11-replicated-transition/RUN.md)

`runs/sum/folds.npz` 保存两种留法的切点缓存、两个真实后缀差和逐法预测。`runs/sum/weights` 保存估计器。其余目录分别存放每折分区及原型、换人映射、测量预算、单元误差、回放结果。`upstream.sha256` 在远端登记所用上游输入。`remote_manifest.json` 登记本轮原始数据、面板、代码、报告、训练及推理产物的字节数和 SHA256。[远端清单](remote_manifest.json)
