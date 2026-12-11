# 授权服务器复算

使用原研究登记的 EKAR 面板与冻结的二维共享流。下述路径在当前授权服务器可用。输出包含每一留出日的两剂量结果、真实行号、完整逐细胞预测、拟合校准权重和回放证据。

~~~bash
cd /root/autodl-tmp/lcw_predictable_cut_innovation_20261211
bash run.sh runs/reproduce
diff -qr runs/final runs/reproduce
sha256sum -c runs/archive.sha256
~~~

核验独立重算留出风险、轨迹、可预测与实测状态分解，并检查同一源折在不同剂量使用逐值相同的训练参数。原始预测、冻结模型和新拟合权重均保留在远程。 [结果](REPORT.md) · [数据及归档哈希](archive.sha256)
