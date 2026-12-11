# 在服务器重跑
训练和验证目录为 /root/autodl-tmp/lcw_culture30_20261203.n3DUWt 。归档的原始工作表可直接复算。为了避免覆盖首次记录，在新的兄弟目录复制脚本并链接 howard 与 supp_tables 后运行以下步骤。数值训练用 numpy、scipy、torch，工作表读取用 openpyxl。

```bash
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=/root/autodl-tmp/lcw_functional_branch30_20261203/deps:/root/autodl-tmp/lcw_three_tests_20261202a/deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py
python models.py
python evaluate.py
python audit.py
python diagnose.py
python middle_contrast.py
python pc9.py
python shared.py
python supp_verify.py
```

howard-tree.json 和 verification.json 含原始Git文件指纹及SHA-256；Hsu等的源RAR和提取目录同在本目录。若需重新提取可运行 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python rar_table.py`。完整模型预测可按各原始行、物理孔号与时钟关联。未把服务器身份验证信息写入研究文件。