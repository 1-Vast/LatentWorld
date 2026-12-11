# 资源计划

正式运行使用 AutoDL 既有 Python 环境，三线程，显式屏蔽 CUDA。运行根目录 `/root/autodl-tmp/lw_state_005/20261207-cpu`。每次通过 Python `resource` 保存 CPU、墙钟及峰值 RSS。GPU 预算暂为 0 分钟。后续 GPU 阶段依赖前置门槛与授权。

本地工作区属于 `1-Vast/cell` 的 `world` 分支，基准 `f5f573348f78672f7a04bd29743dd29c8d1d2691`。建立隔离 `codex/lw-state-005` 工作树以保存本轮源代码快照。冻结 AutoDL 上游是 `3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f`，本轮使用其已存在的归档，工作区的未跟踪源码另外记录。
