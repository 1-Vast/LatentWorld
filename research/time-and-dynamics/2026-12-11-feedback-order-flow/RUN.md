# 授权服务器运行与校验

源数据和上轮已封存的实测时序匹配都从原研究目录读取。保存的预测覆盖各外折、实际序列分支、逐时距事实和探测反馈擦除。两次独立拟合的逐文件检查已通过。

~~~bash
set -eu
cd /root/autodl-tmp/lcw_feedback_order_flow_20261211
bash run.sh runs/reproduce
diff -qr runs/converged runs/reproduce
mkdir -p runs/reproduce_probe
OPENBLAS_NUM_THREADS=1 /root/miniconda3/bin/python -B probe.py runs/reproduce runs/reproduce_probe \
    > runs/reproduce_probe/summary.json
diff -qr runs/probe runs/reproduce_probe
sha256sum -c runs/archive.sha256
~~~

新的档案包含模型、完整预测、验证和摘要。上一轮的真实反向对、九脉冲共同前缀与外部测量的固定哈希见源归档。 [实验](REPORT.md) · [本轮源和文件哈希](archive.sha256) · [冻结来源复跑](../2026-12-11-clocked-order-kernel/RUN.md)
