# LW-MCLT-001 复跑入口

服务器根目录为 `/root/autodl-tmp/lw_protocol_20261207`。`upstream/` 为原协议固定版本的独立检出。运行使用服务器已有验证环境 `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python`，见 [环境回执](evidence/environment.json)。

以下命令从服务器运行根目录执行。只读复算读取保存的预测、目标、掩码及冻结身份，输出评分复算回执。

```bash
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export PYTHONPATH="$PWD/upstream"
for run in development-final historical-7 historical-17 historical-29; do
  "$P" -B code/verify_scores.py "evidence/$run" evidence/split_manifest.json
done
```

完整执行各步输入和路径保存在 `code/finalize.sh`，其中冻结步骤要求使用新的证据目录。该脚本将 H1 通过与失败视为不同执行分支，本轮实际执行的是失败后的基线和历史回放。原有单卡预算账本记录了两次 GPU 进程，重新运行 GPU 需要单独记录占用时长。 [运行脚本](code/remote/finalize.sh) · [账本](evidence/budget_ledger.csv)
