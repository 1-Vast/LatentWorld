# 授权服务器复算

原始数据及完整输出留在已授权服务器。脚本复用当前工作区登记的 LARRY 真实克隆标签和 CHLA-9 作者数据，库的绝对路径由运行脚本给出。比较在同一服务器上从头拟合两个不同的目录，保留生成元、八维状态、全部留出预测和实际观测。

~~~bash
cd /root/autodl-tmp/lcw_progress_frame_branches_20261211
bash run.sh runs/reproduce
diff -qr runs/final runs/reproduce
sha256sum -c runs/archive.sha256
~~~

回放直接读取每个留出折保存的中态、动作转移和冻存读出，验证两段推进、两个半步的区间组合及真实分支评分。两个面板的后续观测覆盖不同，完整预测档中的缺测状态用 NaN 表示，汇总只对预定义的相应子集计分。

[脚本](run.sh) · [训练与评价](experiment.py) · [回放实现](verify.py) · [输入和存档哈希](archive.sha256)
