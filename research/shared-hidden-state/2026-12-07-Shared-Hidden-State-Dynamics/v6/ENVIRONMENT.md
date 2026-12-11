# 环境与连接（实测于 2026-12-08 14:03 UTC+8）

**凭证永不落盘。** 本文件只记端点（host/port/user），密码由操作者在运行时经环境变量注入。

## 1. 连接

仓库既有 `remote/westc_exec.py` 支持端点覆盖，v6 复用它，**没有新增连接代码**（`AGENT.md` §5 的"连接代码只在 `remote/`"因此仍然成立）。

```bash
export CELL_SSH_HOST=connect.westd.seetacloud.com
export CELL_SSH_PORT=18853
export CELL_SSH_USER=root
export CELL_SSH_PASSWORD='<运行时提供>'      # 不写入任何文件
export MSYS_NO_PATHCONV=1                    # Git Bash 必须，否则远端路径被改写

python remote/westc_exec.py exec '<shell command>'
python remote/westc_exec.py put  <local> <remote>
python remote/westc_exec.py get  <remote> <local>
```

| 项 | 值 |
|---|---|
| 端点 | `connect.westd.seetacloud.com:18853`（root） |
| 主机密钥 sha256 | `7d79b1266d43faef3e9a477e71326f6a62c1af1710c87ec8a6f2bf951defe6df` |
| 与仓库 pin 的关系 | **完全一致**（自 2026-11-16 起 westb/westc/westd 共用此 key），故未新增 pin |
| 端口变更 | 仓库 `westd` helper 记的 49725 → 现 18853；同一台机器、同一批数据 |
| SSH 读超时 | 默认 180 s（`CELL_SSH_EXEC_TIMEOUT_SECONDS`）；长任务必须 `setsid nohup ... > log 2>&1 </dev/null &` |

## 2. 主机

| 项 | 值 |
|---|---|
| hostname | `autodl-container-273hrqft4j-e8650475` |
| OS / 内核 | Ubuntu 22.04.1 / Linux 5.15.0-78-generic |
| CPU | 128 核；load average 6.18 / 7.68 / 7.60（**非独占**） |
| 内存 | 1007.5 GiB |
| GPU | NVIDIA GeForce RTX 4090；torch 报 48,508 MiB / nvidia-smi 报 49,140 MiB；驱动 580.105.08 |
| 磁盘 `/` | 30 GiB，剩 25.9 GiB |
| 磁盘 `/root/autodl-tmp` | 650 GiB，**剩 253.2 GiB** |

## 3. 解释器

```
/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
  -> /root/miniconda3/bin/python          Python 3.10.8
```

| 包 | 版本 |
|---|---|
| torch | **2.5.1+cu121**（`cuda.is_available()` 为真，已做真实分配） |
| numpy / scipy | 1.26.4 / 1.14.1 |
| anndata / h5py / pandas | 0.10.9 / 3.12.1 / 2.2.3 |
| scikit-learn / scanpy / ot | **均未安装** |

- **`python3` 不在 PATH**：裸调 `python3` 会 `command not found`，一律用上面的绝对路径。
- v5 的岭/核读出、ED/MMD 都是自写实现，所以缺 sklearn/scanpy/ot **不阻塞**既有管线；v6 若要用其中任何一个，先写进协议并单独验证。
- 建议固定线程以复现计时：`export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`（v5 RUNBOOK 亦如此）。

## 4. 作业纪律

1. 长任务：`cd <workdir> && setsid nohup <cmd> > <log> 2>&1 </dev/null &`，再轮询日志；不要在 `exec` 前台跑。
2. 计时段一律记**墙钟**；主机有外部负载，不能当独占设备时间。
3. 杀进程用括号技巧（`pgrep -f '[n]atural_'`），且**杀手指令与被杀命令不得在同一命令行**（v5 两次自杀 SSH 会话）。
4. 冒烟/调试产物写 `prep/` 或 `runs/<name>/`，与正式结果目录分开；不要把 `--steps 20` 的数字当结果。
5. 单次读取超时 180 s 是**传输**限制，不是运行预算。

## 5. 自检（任何人可重跑）

```bash
python remote/westc_exec.py put <v6>/code/remote/prep_probe.py /root/autodl-tmp/lw_v6_20261208/code/prep_probe.py
python remote/westc_exec.py exec '/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python \
  /root/autodl-tmp/lw_v6_20261208/code/prep_probe.py > /root/autodl-tmp/lw_v6_20261208/evidence/prep_env.json'
python remote/westc_exec.py get /root/autodl-tmp/lw_v6_20261208/evidence/prep_env.json <v6>/evidence/prep_env.json
```

2026-12-08 的首次结果：124,726 字节，sha256 `796c253a59671024f083a260de299c7a666d10365033c17492254fdab7b676fa`；探针本体 sha256 `d3dd1cdf1a828e07e6bcda2a4776e08f0d12833d5bbaa0362cefed5eb2a6aa18`。
