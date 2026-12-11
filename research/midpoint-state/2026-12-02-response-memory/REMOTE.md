# 服务器复现记录

实验在 `/root/autodl-tmp/lcw_response_memory_20261202` 运行。克隆原始计数和表达、其他面板、冻结权重、各折逐个体预测与候选检查点保存在服务器。仓库收录脚本、训练前协议、各折 20 轮开发决策、摘要及独立复算回执。

## 从原始输入复跑

以下为服务器 Bash 命令。先将研究分支检出至 `checkout`，用另一个空目录接收复跑结果。服务器实验用 Python 3.10、PyTorch 2.5.1、NumPy 1.26.4，在线程数固定的 CPU 上训练。输入包括既有研究冻结的基因面板和比较模型；各脚本在归档服务器使用既有路径，移到其他机器时须同时提供对应文件。

```bash
study="$checkout/research/2026-12-02-response-memory"
core=/root/autodl-tmp/lcw_v4_integration_20261202/release
raw=/root/autodl-tmp/lcw_three_tests_20261202a
frozen=/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz
old=/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration/production
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$core:/root/autodl-tmp/lcw_time_core_ba8d2e46/test-deps:/root/autodl-tmp/lcw_server_rollout_20261201/deps:$raw/deps"

"$py" "$study/clone_study.py" --out clones-final
"$py" "$study/verify_clone.py" --out clones-final --write clones-final/verification.json
"$py" "$study/cross_readout.py" --clones clones-final --out cross
"$py" "$study/extract_cells.py" --archive "$raw" --panel "$frozen" --out cells.npz
"$py" "$study/measurement.py" --cells cells.npz --out measurement
"$py" "$study/signal_probe.py" --cells cells.npz --clones clones-final --out signal.json
"$py" "$study/clock.py" --core "$core" --panels "$raw/development-panels.npz" --out clock-run
"$py" "$study/verify_context.py" --core "$core" --cells cells.npz --clone-panel "$frozen" --measurement measurement --panels "$raw/development-panels.npz" --clock clock-run --out context-verification.json
"$py" "$study/native/native_memory.py" --core "$core" --archive "$old/inputs/edges.npz" --checkpoint "$old/artifacts/base.pt" --out native-run
"$py" "$study/native/verify_native.py" --run native-run --archive "$old/inputs/edges.npz" --checkpoint "$old/artifacts/base.pt" --out native-run/verification.json
"$py" "$study/external/check.py" --previous "$study/../2026-12-02-predictive-branches/external/run.py" --out external/final
"$py" "$study/external/verify.py" --out external/final
```

## 核对输出

服务器从 [归档提交 68227e5](https://github.com/1-Vast/LatentWorld/commit/68227e53fcaf06d17c6898586ebbdba9501fb6aa) 解包代码到独立目录，重新训练五折双路线的全部 20 轮。各折筛选轨迹、最终外测、交叉读出和独立复算等 18 份 JSON 与提交中发布的数值逐项相同。[服务器输出](publication-check.txt)

- 姐妹克隆面板可在 `clones-final` 中按外折查看权重、开发回执及预测。[冻结配置](clone-frozen.json) · [独立 NumPy 权重回放](clone-verification.json)
- D2、D4、D6 的原始细胞拆半、对照与交叉读出使用同一基因顺序。[测量复算](context-verification.json) · [交叉读出](cross.json) · [可重复信号](signal.json)
- Cuomo、Jerber 和 MCF10A 各使用自己的数据、开发划分及评价单位。[Cuomo](CLOCK.md) · [Jerber](native/verification.json) · [MCF10A](external/verification.json)

首次开发检查发现克隆试验第四轮候选对预测没有实际影响，相关日志留在服务器。采用连续尺度收缩后重新运行全部轮次，仓库中十份分折轨迹和所有主要结果均取自重跑。
