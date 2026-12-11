# 在授权服务器复现

使用归档目录 `/root/autodl-tmp/lcw_branch_function_20261204.WfLjz3` 的代码。新建一个空的工作目录，复制本次研究的 Python 文件和两份协议到其中，然后在该空目录执行下列命令。读取作者原始文件的旧解析器及依赖由绝对路径确定，来源指纹保存在 [复现回执](reproduction.json)。

```sh
export PATH=/root/miniconda3/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/root/autodl-tmp/lcw_three_tests_20261202a/deps-official:/root/autodl-tmp/lcw_server_rollout_20261201/deps:/root/autodl-tmp/lcw_functional_branch30_20261203/deps:/root/autodl-tmp/lcw_midpoint_diagnosis100_20261203/deps:/root/autodl-tmp/lcw_menu50_20261203.uE2PHH/deps
python fit.py --audit
python score.py predictions
python fit.py --out clean --rebuild --audit
python score.py clean
python audit_function.py predictions
python repair.py repair
python repair.py repair_replay
python reproduce.py
```
