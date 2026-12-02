# 服务器与离线推理

从[已标记的研究提交](https://github.com/1-Vast/LatentWorld/commit/5b1e31b5299a1bada6d3e79e5971a2201eb3548c) 解包到干净目录，重新训练并复核了克隆、供体和 ERK 面板。独立回放最初发现旧窗口脚本在 Git 与 Linux 归档中的换行字节不同。验证正文相同后，对源脚本按 LF 核验指纹；原始数据指纹仍按字节核验。复跑后，全部记录的评分、开发选择、归属反例与打包样例输出一致。[发布复跑回执](publication.json)

复现实验使用 Python 3.10 和 NumPy。正式评估与测试另用服务器原 v4 的 PyTorch 环境。下载仓库内的示例权重即可在本地生成 D4 和 D6，无需安装训练所用的数据依赖。[离线推理命令](EXAMPLE.md)

服务器研究根目录是 `/root/autodl-tmp/lcw_world30_20261202`。其中 `clone-run/fold0` 至 `fold4` 保存训练与开发克隆 ID、各候选的预测、最终权重、比较路线和全部外测 RNA；`natural-run`、`external-run` 保存两个独立实验的逐样本输出。下面从已检出本研究的绝对路径启动，建议在单独的输出目录中运行。

```bash
study="$checkout/research/2026-12-02-world30"
raw=/root/autodl-tmp/lcw_three_tests_20261202a
panel=/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz
prev=/root/autodl-tmp/lcw_response_memory_20261202
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$checkout:/root/autodl-tmp/lcw_time_core_ba8d2e46/test-deps:/root/autodl-tmp/lcw_server_rollout_20261201/deps:$raw/deps"
"$py" -B "$study/clone/study.py" --data "$panel" --previous "$prev/clones-final" --out clone-run
"$py" -B "$study/verify_clone.py" --run clone-run --out clone-verification.json --example-dir example
"$py" -B "$study/swap_diagnostic.py" --run clone-run --out swap-diagnostic.json
"$py" -B "$study/natural/update.py" --raw "$raw" --clones "$panel" --cells "$prev/cells.npz" --out natural-run
"$py" -B "$study/natural/verify.py" --raw "$raw" --clones "$panel" --cells "$prev/cells.npz" --run natural-run --out natural-run/verification.json
"$py" -B "$study/external/memory.py" --previous "$study/../2026-12-02-predictive-branches/external/run.py" --out external-run
"$py" -B "$study/external/verify.py" --prior-verify "$study/../2026-12-02-response-memory/external/verify.py" --out external-run
"$py" -B "$study/external/decompose.py" --out external-run
"$py" -B "$study/core_replay.py" --core "$checkout" --run clone-run --panel "$panel" --out core-replay.json
"$py" -B -m pytest -q "$checkout/tests"
```

冻结面板与关联的基因筛选收据同目录。LARRY 使用与上一轮相同的五折和源归档，Jerber 使用既有的训练、开发、留出供体，MCF10A 在原始光输入与连续观测上按生物重复留出。启动实验的传输清单保存在本机 `D:/cell/remote/lcw_world30_20261202`。分折权重和全次序回放用 [克隆复核](clone-verification.json) 核对；实际细胞的中途更新用独立的原始空间正则回归方程核对；MCF10A 的 [独立回执](external/verification.json) 记录窗口、个体预测和交换误差的重算。重新执行仓库源码即可生成例子的期望输出。
