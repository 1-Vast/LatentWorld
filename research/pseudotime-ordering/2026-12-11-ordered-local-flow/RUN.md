# 运行与证据存档

在已授权服务器的研究区执行。源数据和先前冻结的教师采用原有路径，脚本启动时记录输入 SHA-256。主结果、模型、逐群体完整预测及静态图全部在服务器。

~~~bash
cd /root/autodl-tmp/lcw_ordered_local_flow_20261211
bash run.sh runs/new_primary
bash run.sh runs/new_sensitivity --gradient-ratio 0.6
diff -qr runs/complete runs/new_primary
diff -qr runs/complete_sensitivity runs/new_sensitivity
sha256sum -c runs/archive.sha256
~~~

原型依赖此前归档的自然时序面板、Tabula Sapiens 训练侧静态几何、两个冻结扩散教师，以及共享状态的既有数据加载和汇总程序。每个预算文件保存八维状态、生成元、读出、开环与观测更新预测、错换和真实持出 RNA。独立回放用矩阵指数从保存中态重算末端及实际切后变化，同时核对把剩余时距拆半后的区间组合。持出的培养池按共享规范供体合并为连通分量。

[报告](REPORT.md) · [模型训练](fit_order.py) · [独立回放](evaluate_order.py) · [文件哈希表](archive.sha256)
