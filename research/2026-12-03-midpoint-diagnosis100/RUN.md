# 服务器复现

实验目录为 `/root/autodl-tmp/lcw_midpoint_diagnosis100_20261203`。在服务器进入该目录，执行 `bash reproduce.sh /root/autodl-tmp/lcw_midpoint_diagnosis100_replay`，最后一个参数使用新的输出目录。本地远程调用脚本位于 [lcw_midpoint100_reproduce.sh](REMOTE-ARTIFACTS.md)。脚本复用已校验的数据文件，在新目录重新训练，并与首次结果核对。

1. `data.py` 按作者克隆缩写连接两批 TPM 与活动度随访表，按首段稳定划分。
2. `experiment.py develop` 保存共同项和 100 轮逐折选择。`experiment.py test <锁摘要>` 在外层保留组读取结果。权重和全量功能预测在远端 results/weights 和 results/predictions.npz。
3. `cross_origin.py` 重放原肺癌研究中四个可用亲本，复用历史共同项。`alk.py` 对 H3122 的原始发表图形标记和表达数据进行独立分析。
4. `diagnostics.py` 枚举准确的同协议置换、计算经验下界及附加测量敏感性。`passage.py` 拆分 RNA 传代分析。`verify.py` 从作者文件复核样本与评分。

Busch 的随访功能效用沿用作者 Toxicity 字段（百分数尺度，高值代表更多杀伤），没有对单个克隆的响应结果再次归一化。H3122 使用 100 减去图上的归一化存活百分比。原肺癌面板沿用相对 AUC 效用。三套数据不汇总为一个误差。项目既有的 pandas、SciPy 和 PyMuPDF 环境由脚本指定，研究独立目录下的 pyreadr 用来读取 RDS。作者脚本没有执行。训练和推理均在远端 CPU 单线程 BLAS 执行。
