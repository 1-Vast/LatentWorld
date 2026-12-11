# 数据匹配与核验

| 研究和来源 | 可以对齐的实验单位 | 用途和边界 |
|---|---|---|
| Busch 等，WM989 A6-G3 二线药筛，GSE310838、作者随访面板 A | 亲本 RNA；同一亲本在两种首段选择压力下得到的 13 个克隆；每个克隆的 RNA、20 种后续药物的八剂量两重复 CellTiter-Glo。药效表的 CellLine 与 RNA 样本缩写由补表 3 核实。第二次 RNA 批次 23 个 GEO 样本逐个与作者 TPM 表匹配 | 新的功能研究。与旧 WM989 克隆研究共享亲本背景；作者第一次 RNA 测序沿用 Goyal 等所述研究。克隆经扩增，RNA 与功能实验平行取样。第一批部分标记 Early、Late1、Late2，故附传代敏感性。两功能重复属于技术重复。第二动作菜单是作者由前期药筛筛出的 20 药，结果适用于该菜单。[论文](https://pubmed.ncbi.nlm.nih.gov/40654745/) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE310838) · [作者数据目录](https://www.dropbox.com/scl/fo/ypo6kxbx314nwbtwg1ei8/APgWeR0t0Y2-o5ETx89aK4g?rlkey=pa2jv5wldexz43m6t1rl27erx&dl=0) |
| Vander Velde 等，H3122，GSE144282 | 同研究亲本及三种可对齐的耐药衍生株 RNA；图 1a 中三株在四种第二动作下的存活率均值 | 与 Busch、原奥希替尼面板不同的亲本及研究。按基因标识对 RNA/ChIP 联合导出表去重，重复行的 4 个 RNA 值完全一致，保留 43,869 个基因标识。只比较可对齐的 3 个首段；每种各一株。官方 Source Data 压缩包是免疫印迹，故从正式发表 PDF 的实验均值矢量点读取 12 个功能终点。浓度、图形与核对方法见附属协议。[论文及图 1](https://www.nature.com/articles/s41467-020-16212-w) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144282) · [读图协议](ALK_PROTOCOL.md) |
| Criscione 等，GSE193258 | 同研究有亲本与首段末 RNA 的 H1975、HCC2935、HCC827、PC9。功能端按同一细胞系与两个相同对照 AUC 匹配候选药 | 既有研究的多亲本诊断。只抽四条实测齐全的线，直接加载上轮对应留二折的共同响应，并逐候选组与旧预测文件核对。报告量纲为相对生长曲线面积。[论文](https://www.nature.com/articles/s41698-022-00337-w) · [旧面板记录](../../multistep-intervention/2026-12-03-functional-branch30/DATASETS.md) |
| RCCL 耐药细胞库；GSE232693 | RCCL 官方库提供多亲本、适应药和后续药敏；GSE232693 提供五条黑色素瘤线的亲本和耐药表达 | 本次未核实这两项之间的同一衍生株及同背景多药结局对应。仅列检索线索。[RCCL](https://www.wass-michaelislab.org/rccl/index.php) · [GSE232693](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE232693) |

原论文、样本表、作者处理数据和读取回执放在远端 raw。下载了 GEO 提交计数以备核对；主实验使用作者公布的两批处理后 TPM。对照、随访药效表和 RNA 均在远端读取。公开获取不自动说明可重新分发。[12 个数据与文档来源及 SHA-256](sources.json)
