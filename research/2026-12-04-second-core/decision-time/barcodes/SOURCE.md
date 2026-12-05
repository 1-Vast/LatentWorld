# 两段克隆条码的样本单位与收集时间

Schaff、Fasse 等在同一个 WM989 亲本母池预留处理前样本，然后将细胞分别置于顺铂、CoCl₂ 应激、达拉非尼＋曲美替尼三种条件，每种条件最初各铺 18 块板。4 周后每个条件取四分之一材料检测，其余平分至三个后续动作。gDNA 官方文件记录一个起点、三个中态及九个终点。每个首段仅有一个能与三支后续样本一一对应的群体组成。作者另做了生物重复检验单药克隆存活的稳定性，也用分选后的 CD130 高低状态验证了特定处理后的克隆形成；这两组都没有重复整个三乘三决策菜单。[原文 STAR Methods](https://www.cell.com/article/S2405471224000322/pdf) · [作者分析代码](https://github.com/SydShafferLab/Schaff_and_Fasse_Cell_Systems)

**时间。** 顺铂的 4 周方案包含首 3 天给药和后续恢复。CoCl₂ 应激和联合靶向方案在该段持续。达拉非尼＋曲美替尼续用组接近满汇合，第二段第 2.5 周提前取样。将该组排出后有 8 个相同时长的终点，其中 6 个变更动作、2 个续用。[作者实验与数据](https://pubmed.ncbi.nlm.nih.gov/38401539/)

**克隆频数。** 使用作者处理过的全量 gDNA 文件及其特征参考表，根据作者规则用参考序列映射为谱系名。按生物条件合并测序与扩增分件。六个人工标准克隆从所有分布中去除。它们原用于数量标定，包括各两个 50、500、1000 细胞的标准。它们可以标定所测沉淀中的基因组当量；从各支不同取样及回收后的频数，直接推断整个培养的活率还需要额外验证。本研究端点限于可归属克隆的相对丰度。完整单细胞 RNA 参考数据另存于 GSE253739。正式 2,048 基因训练集没有连接到该母池的条码，这项观测只能在有实际条码或其他谱系追踪的子集上提供监督。[作者 gDNA 文件](https://doi.org/10.6084/m9.figshare.25024466) · [单细胞 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253739)

**下载和可复现性。** 仅传输 Figshare 登记的 `starcode_outputs.zip` 中 gDNA 成员及 `FeatureReference_filtered.csv`。公共下载经短时签名跳转。使用本机作网络转发，原始读数、展开、计数、训练和完整预测保存在服务器。为节约链路，部分成员依照通用条码列无损传输第二列，服务端重建原始字节并按归档长度和 ZIP CRC 逐项确认。作者的单细胞摘要曾筛选同时出现在中态和两个终点的 93 个克隆；本次使用的 gDNA 输入不经过该筛选。[传输实现](fetch.py) · [原表重建](prepare.py)

远端完整实验目录为 `/root/autodl-tmp/lcw_barcode_flow.EWRZ8MK4`。以下命令在该目录运行，依赖 NumPy、pandas 和 SciPy。

```sh
python prepare.py pooled
python model.py counts-pooled.npz pooled
python selection.py counts-pooled.npz sel-pooled.json
python verify.py pooled counts-pooled.npz verification-pooled.json
python replay.py
```
