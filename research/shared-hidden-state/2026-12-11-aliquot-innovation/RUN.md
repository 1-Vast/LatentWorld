# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_aliquot_innovation_20261211。既有 RNA 袋、心肌矩阵、保存中态、逐群体预测、错换矩阵和拟合参数都留在服务器。本地保留代码、审计回执、汇总与对应指纹。

~~~bash
D=/root/autodl-tmp
cd "$D/lcw_aliquot_innovation_20261211"
P=/root/miniconda3/bin/python
C="$D/lw_state_007/20261208"
export PYTHONPATH="$D/lcw_end_to_end_pretraining_20261211:$D/lcw_rollout_supervision_20261211:$D/lcw_action_conditioned_distribution_flow_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/lcw_functional_branch30_20261203/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B innovation.py
(
  export PYTHONPATH="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages:$C/external_gse175634:$C/e04/code:$PYTHONPATH"
  "$P" -B prepare_cardiac.py
)
"$P" -B cardiac.py
"$P" -B verify.py
~~~

复跑在独立目录复用同一个经过验证的心肌半样本输入，并重新拟合全部比较方法。预训练数据轴、RNA 群体袋和心肌原始载荷分别沿用下列旧协议。数值复算核对保存态与完整预测，独立重拟合另行以两个输出汇总和证据回执逐字节对照。 [互斥细胞构造](../2026-12-11-end-to-end-pretraining/RUN.md) · [心肌原始载荷指纹](../2026-12-07-Shared-Hidden-State-Dynamics/v5/evidence/gse175634_inputs.sha256)
