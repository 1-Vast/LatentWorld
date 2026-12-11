# v6 复跑手册（准备阶段已验证的命令）

远端作业根：`/root/autodl-tmp/lw_v6_20261208/`，本次新建，结构 `code/ evidence/ prep/ runs/`（`runs/` 留给正式实验）。
解释器（下称 `$P`）：

```
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
```

## 1. 连接

见 `ENVIRONMENT.md` §1。要点：`CELL_SSH_HOST=connect.westd.seetacloud.com`、`CELL_SSH_PORT=18853`、`CELL_SSH_PASSWORD` 运行时注入、Git Bash 加 `MSYS_NO_PATHCONV=1`。

## 2. 环境收据（可随时重跑，只读）

```bash
python remote/westc_exec.py put "<v6>/code/remote/prep_probe.py" /root/autodl-tmp/lw_v6_20261208/code/prep_probe.py
python remote/westc_exec.py exec "$P /root/autodl-tmp/lw_v6_20261208/code/prep_probe.py > /root/autodl-tmp/lw_v6_20261208/evidence/prep_env.json"
python remote/westc_exec.py get /root/autodl-tmp/lw_v6_20261208/evidence/prep_env.json "<v6>/evidence/prep_env.json"
```

## 3. 端到端冒烟（**这不是结果**）

```bash
cd /root/autodl-tmp/lw_state_007/20261208/natural
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$P" natural_gpu_rankfix.py --out /root/autodl-tmp/lw_v6_20261208/prep/smoke_pca_s7 \
     --steps 20 --seeds 7 --fractions 0.25 --arms direct
```

2026-12-08 实测：墙钟 6.4 s，`run.json` 记 `n_windows 158 / n_train 82`、`per_edge.jsonl` 记 `n_train 22`、参数 16,317、GPU 峰值 18.8 MB、划分 sha256 `334c3204…`。
**读 `run.json` 的 `n_train` 会得到 82，而实际训练的是 22 窗**（`PREP_REPORT.md` §4）。

判读：损失单向下行 + 划分哈希一致 = 链路可用；**任何"恰好 1.000 / 恰好 0"的整数值先怀疑代码错**（v5 的 `indptr` 陷阱曾让整张表变成 1.000）。

## 4. v5 既有命令（若要引用或复跑，先确认代码哈希未变）

完整清单在 `v5/EXPERIMENT_RUNBOOK.md`。最常被引用的三条：

```bash
# 继承编码器的共享转移（DP0 = e04 权重）
"$P" natural_gpu_rankfix.py --out <out> --representation inherit \
     --checkpoint ../e04/results/a2-full-s19/step-5000.pt \
     --axis ../e04/data/axis.tsv --model-dir ../e04/code
# 逐边评分
"$P" score_natural.py <run-dir> <summary.json>
# 独立核读出
"$P" natural_reader.py --out <out> --load-run <run> --reader-kernel \
     --representation inherit --checkpoint ../e04/results/a2-full-s19/step-5000.pt ...
```

D1→D2 迁移需一致加 `--mask-coverage-npz /root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz`。
`--representation pca` 与 `pca_rankfix` 不同：旧 `pca` 的 22 窗含部分零奇异方向，**v5 的正式复核用 `pca_rankfix`**。

## 5. 运维陷阱（按踩到的顺序）

| 陷阱 | 症状 | 处置 |
|---|---|---|
| `python3` 不在 PATH | `command not found` | 一律用 `$P` 绝对路径 |
| Git Bash 改写远端路径 | 远端路径变成 `C:/...` | `MSYS_NO_PATHCONV=1` |
| 前台跑长任务 | SSH 180 s 后断开、误判失败 | `setsid nohup <cmd> > log 2>&1 </dev/null &` 再轮询 |
| 杀进程误杀自己的会话 | SSH 直接断 | `pkill -f '[n]atural_'`，且被杀的字符串不出现在同一条命令行里 |
| 冒烟产物混进结果 | 把 `--steps 20` 的数当结论 | 一律写 `prep/` 或 `runs/<name>/` |
| 磁盘 | `/root/autodl-tmp` 剩 253 GiB | 任何 ≥50 GiB 下载前先出清理清单并记账 |
| 非独占 GPU | load 6–8，计时不稳 | 只记墙钟；不把并发时间算成独占设备时间 |
| 缺包 | sklearn/scanpy/ot 未装 | 不要在实验中途装；要用先写进协议并单独验证 |

## 6. 目录约定

```
/root/autodl-tmp/lw_v6_20261208/
  code/     v6 上传的脚本（sha256 与本地 v6/code/remote 一致）
  evidence/ 运行收据
  prep/     冒烟与调试
  runs/     正式实验（一个实验一个子目录，内含 run.json + per_edge.jsonl + predictions.npz）
```

复用 v5 的只读资产**不要复制**，按 `DATA_INVENTORY.md` 的路径直接引用。
