# 服务器上的可复核产物

服务器研究目录为 `/root/autodl-tmp/lcw_three_tests_20261202a`。本次子研究的工作站交付是协议、脚本、分组指标、校验回执和中文报告。逐基因预测、检查点和原始大文件均存服务器。原始组学下载中的 H5MU 采用验证了 HTTP 206 区间的定向读取，归档实际用于评分的切片和上游 URL。[逐文件字节数与 SHA-256](remote-artifacts.json) · [先前暂存文件的逐字节归档回执](migration-verified.json)

|相对服务器目录的路径|内容|
|---|---|
|`project/research/2026-12-02-core-integration/architecture/`|四份 16 维低秩和两份原生 Transformer 的原检查点、历史预测与重放代码|
|`selected-readouts.npz`|开发选定的低秩残差比例、直接位移读出、克隆直接及递推线性权重；重新载入后逐向量复算。[验证回执](selected-readouts.json)|
|`codec-pred.npz`、`direct-control-pred.npz`|每个留出组、起点、跨度和模型的未来预测，附实际终点与组标识|
|`branch-pred.npz`、`clones-pred.npz`|供体、培养分支、姐妹克隆的真实终点及各模型分支预测|
|`increments-pred.npz`、`multiome-pred.npz`|时间、组成、图乱序、跨供体 ATAC 各对照的完整未来预测|
|`larry-source/`、`GSE100521_non-normalized.txt.gz`|克隆实验四个原始文件和供体原始芯片测量|
|`multiome-source/`、`multiome.npz`|12 份条码互斥的 donor × day RNA 与 ATAC 切片及统一特征矩阵|
|`transferred/`、`preflight/`|校验迁移的历史中间档和两份预检切片。正式 ATAC 评分统一从作者的二值峰层重取|

从上述服务器目录运行以下命令可独立核对留出预测。全量重放还可依次运行 `remote_replay.py`、`archive_readouts.py`、`multiome_panel.py`、`multiome_test.py`、`multiome_verify.py` 和 `artifact_inventory.py`。重放会在此服务器研究目录内重新生成派生文件。[主实验服务器回执](server-replay.json) · [组学补充复核](multiome-verification.json)

```sh
cd /root/autodl-tmp/lcw_three_tests_20261202a
export PYTHONPATH="$PWD/deps-official:/root/autodl-tmp/lcw_server_rollout_20261201/deps"
export LW_RESEARCH_ROOT="$PWD/project/research"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/root/miniconda3/bin/python -B verify.py
/root/miniconda3/bin/python -B multiome_verify.py
```
