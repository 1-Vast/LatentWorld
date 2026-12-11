# 授权服务器复算

在授权服务器的 `/root/autodl-tmp/lcw_observable_branch_state_20261211` 运行。原始计数、父模型训练和切分、权重及逐折完整预测都保留在服务器。

```sh
D=/root/autodl-tmp
SOURCE="$D/lcw_clonal_rna_branch_flow_20261211"
COUNTS="$D/lcw_v5_report10_20261203/history/wm989_counts.npz"
export PYTHONPATH="$SOURCE:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/root/miniconda3/bin/python -B project_flow.py --strict "$SOURCE/strict" --counts "$COUNTS" --out runs/reduced
sha256sum -c result.sha256
```

复算包括 40 个整路线留出折及 5 个已见路线诊断折。原七维与直达回放先核对每一条有效记录，随后在聚合评分层再次与正式父结果比较。新预测包、逐条损失和源文件由服务器清单校验。
