# 2026 年可预测表示、动作推演与虚拟组织的定向文献核查

检索截止 2026-12-01。本文承接 `../2026-12-01-celcomen-mechanism/REPORT.md` 中关于冻结程序坐标、可复用动作入口、多步响应与动作选择的具体问题。收录 5 篇视觉世界模型工作和 7 篇细胞、组织与评价工作。CVPR、ICLR 采用官方 proceedings 核实身份，NeurIPS 采用官方 2026 收录目录与作者原文分别核实状态和方法。生物学采用期刊原文、PMC 原文及作者预印本。研究摘要中的性能均为作者报告，本次未重跑模型。

本文将“可迁移到本项目的实验问题”作为阅读目的。关于项目应怎样验证的句子是本次分析。论文是否在细胞上验证、是否有真实多步顺序实验、是否有闭环动作收益，均按实际阅读范围保留边界。

## 1. 可以改变当前研究决定的证据

GRWM 通过真实状态 oracle 与学习表示的比较，把长程预测失败定位到表示几何。InternVideo-Next 把表示构建与冻结目标上的预测分开。两者共同支持在相同转移头下比较 RNA、固定程序、学习表示，以及相同表示下比较转移头的交叉诊断。具体对照仍要在项目数据上建立。[GRWM，§§4–6](https://openaccess.thecvf.com/content/CVPR2026/papers/Xia_Cloning_Deterministic_Worlds_The_Critical_Role_of_Latent_Geometry_in_CVPR_2026_paper.pdf) · [InternVideo-Next 正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_InternVideo-Next_Towards_World-Understanding_Video_Models_CVPR_2026_paper.html)

EAWM 和 Sparse Imagination 的结果包含策略或控制表现，因此世界模型的用途可以通过实际选择产生的回报检验。CellOS 的 JEPA 主要对齐同一细胞的两个视图，VirTues 主要验证跨面板、跨队列组织表示。把它们借到本项目时，仍需专门测量动作条件下的未来信息、开环预测和决策后悔值。[EAWM 正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc09b26b85ab3abb2832bd555a2e4215-Abstract-Conference.html) · [Sparse Imagination 正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a750d52284ff70c6d6bab8072c392d74-Abstract-Conference.html) · [CellOS 原文](https://www.biorxiv.org/content/10.64898/2026.06.18.733163v2.full) · [VirTues 原文](https://www.nature.com/articles/s41586-026-10884-y)

DynaVelo 的已发表证据已包括潜空间 ODE、状态特异调控与真实扰动检验。PHAROS 已将冻结细胞预测器接入目标导向序列搜索。项目贡献需要落在独立起点、真实时钟和真实处理顺序的可重复预测，以及该预测改善动作选择的证据上。以下各篇分别说明重叠位置。[DynaVelo 原文](https://www.nature.com/articles/s41587-026-03348-1) · [PHAROS 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13622985/)

## 2. 视觉与世界模型，5 篇

### V1. Cloning Deterministic Worlds — GRWM

- **身份与年份**。CVPR 2026 正式论文，June 2026，pp. 32602–32612。作者 Zaishuo Xia 等。正式题名为 *Cloning Deterministic Worlds: The Critical Role of Latent Geometry in Long-Horizon World Models*。[CVF 书目页](https://openaccess.thecvf.com/content/CVPR2026/html/Xia_Cloning_Deterministic_Worlds_The_Critical_Role_of_Latent_Geometry_in_CVPR_2026_paper.html)
- **机制与实验证据**。§§4–6 比较 ground-truth state oracle 与 VAE 表示，引入时间相近性和均匀覆盖的几何正则。三个固定地图确定性环境提供动作—观察序列，用逐帧 MSE 随预测跨度的曲线检验误差积累。作者报告几何正则降低长程误差。实际阅读为摘要、§§3–6 可见正文，证据 P。[原文 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Xia_Cloning_Deterministic_Worlds_The_Critical_Role_of_Latent_Geometry_in_CVPR_2026_paper.pdf)
- **本项目可用处**。可采用“固定转移头，交换状态表示”的诊断。迁移时要检验不同但 RNA 相似的状态是否有不同动作后果。其确定性仿真与单一真值未来的条件，需要在细胞群体分布上重新定义。论文链接的作者代码可获取，本次未运行。[作者代码](https://github.com/XiaFire/Clone_Deterministic_Environment)

### V2. InternVideo-Next

- **身份与年份**。CVPR 2026 正式论文，June 2026，pp. 16966–16976，题名 *InternVideo-Next: Towards World-Understanding Video Models*。[CVF 书目页](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_InternVideo-Next_Towards_World-Understanding_Video_Models_CVPR_2026_paper.html)
- **机制与实验证据**。Encoder–Predictor–Decoder 中，第一阶段以条件扩散解码和图像语义先验塑造表示，第二阶段预测冻结第一阶段目标以减少捷径。补充 §B 明确报告动作识别、冻结骨干上的 ScanNet/KITTI 深度估计，以及 Waymo 运动读出。这里的动作识别提供语义能力评估。实际阅读为摘要及补充 §B，证据 P。[补充原文](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_InternVideo-Next_Towards_World-Understanding_CVPR_2026_supplemental.pdf)
- **本项目可用处**。可把可解码性、语义和未来可预测性分别测量，使用固定 RNA 读出检查抽象是否丢失效应。动作条件多步控制仍需项目自己的独立验证。[正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_InternVideo-Next_Towards_World-Understanding_Video_Models_CVPR_2026_paper.html)

### V3. Sparse Imagination for Efficient Visual World Model Planning

- **身份与年份**。Junha Chun、Youngjoon Jeong、Taesup Kim，ICLR 2026 正式 proceedings 收录。会议身份由出版页确认，未以个人简历替代。[ICLR 正式书目页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a750d52284ff70c6d6bab8072c392d74-Abstract-Conference.html)
- **机制与实验证据**。以 randomized grouped attention 训练视觉 Transformer 世界模型，推演时降低参与预测的 token 数，在效率与控制表现之间调节。作者摘要报告保留任务表现并减少规划计算，也涵盖真实任务与 VLA 接口。本次阅读正式摘要与作者仓库说明，证据 A/P，未逐项核对全文数值。[正式摘要](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a750d52284ff70c6d6bab8072c392d74-Abstract-Conference.html) · [作者代码](https://github.com/joon-stack/sparse_imagination)
- **本项目可用处**。群体 token 或空间邻域压缩可以按“相同目标效用下的计算量”评价。需要对稀有亚群和局部扰动入口另设读出，检验压缩后的可用信息。

### V4. From Observations to Events — EAWM

- **身份与年份**。Zhao-Han Peng 等，*From Observations to Events: Event-Aware World Models for Reinforcement Learning*，ICLR 2026 正式 proceedings。[正式书目页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc09b26b85ab3abb2832bd555a2e4215-Abstract-Conference.html)
- **机制与实验证据**。自动 event generator 与 Generic Event Segmentor 产生事件及边界，事件预测塑造表示。实验覆盖 Atari 100K、Craftax 1M、DeepMind Control 500K 和 DMC-GB2 500K，摘要报告相对于强 MBRL 基线的性能提升为 10%–45%。这是作者在这些游戏和控制预算上的报告。实际阅读正式摘要，证据 A。[正式摘要与代码链接](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc09b26b85ab3abb2832bd555a2e4215-Abstract-Conference.html)
- **本项目可用处**。可研究状态变化是否应按过程阶段或响应事件建模。真实采样时刻、处理开始和结束仍要进入状态转移定义。数据驱动事件边界的生物含义需要独立读出支持。

### V5. ThinkJEPA

- **身份与年份**。*ThinkJEPA: Empowering Latent World Models with Large Vision-Language Reasoning Model*。arXiv v1 为 2026-03-23。NeurIPS 官方 Downloads 2026 目录包含同题名，单篇 poster 页面本次受 robots 限制，未核实最终页码和最终稿相对于 v1 的修改。因此方法细节按 v1 记录，会议收录按官方目录记录。[arXiv v1](https://arxiv.org/html/2603.22281v1) · [NeurIPS 2026 官方目录](https://neurips.cc/Downloads/2026)
- **机制与实验证据**。§3 用稠密 JEPA 分支预测未来潜 token，VLM 分支提取稀疏、长时间视野的多层特征并通过 FiLM 注入。§4 在 EgoDex/EgoExo4D 评估手部轨迹和递归潜预测，报告 ADE、FDE 等指标。实际阅读 §§3–4 及附录可见内容，证据 P。[原文 §§3–4](https://arxiv.org/html/2603.22281v1)
- **本项目可用处**。外部知识可作为预测器条件，需比较增加信息与增加容量。§3.2 的 VLM 采样公式覆盖整个输入 clip，迁移为前瞻任务时必须明确其最后可见时刻，并审查是否覆盖预测区间。该疑问来自本文对公式与部署条件的比较。闭环控制收益还需单独验证。[原文 §3.2](https://arxiv.org/html/2603.22281v1)

## 3. 细胞、组织和评测，7 篇

### B1. VirTues — 真实组织基础模型

- **身份与年份**。Johann Wenckstern 等，*The Virtual Tissues foundation model resolves spatial proteomics across scales*，Nature，在线 2026-08-05，vol. 657，pp. 744–754。在线日期和卷期日期分开记录。[期刊原文](https://www.nature.com/articles/s41586-026-10884-y)
- **机制与实验证据**。marker 的蛋白序列嵌入、空间与 marker 分解注意力，以及 cell/niche/tissue summary tokens 支持跨面板层级表示。Methods 的预训练为 masked intensity reconstruction。实验包括跨队列 marker 重建、细胞分割与分类、niche 注释和组织级读出。Discussion 将时间分辨与生成动力学列为后续扩展。实际阅读摘要、Methods 相关节、Discussion，证据 P。[原文 Methods 与 Discussion](https://www.nature.com/articles/s41586-026-10884-y)
- **本项目可用处**。组织表示的层级、测量面板迁移和空间上下文有直接参考价值。时间、动作入口和邻域响应需要另建监督。训练模型与代码可获取性只核验到原文 availability 入口，未安装或运行。[原文 availability](https://www.nature.com/articles/s41586-026-10884-y)

### B2. TxPert

- **身份与年份**。Frederik Wenkel 等，*TxPert: using multiple knowledge graphs for prediction of transcriptomic perturbation effects*，Nature Biotechnology，2026-05-01。正式网页题名与 PDF 使用的早期长题名不同，DOI 相同。[期刊书目与原文](https://www.nature.com/articles/s41587-026-03113-4)
- **机制与实验证据**。将 batch-matched control 的 basal state 与多个 gene/product knowledge graph 得到的扰动嵌入组合，预测表达终点。评估包含未见单扰动、双扰动与跨细胞系迁移，比较图、架构与数据贡献。实际阅读摘要及 PDF §§2.2、Methods 输入定义与代码声明，证据 P。[原文 PDF](https://www.nature.com/articles/s41587-026-03113-4.pdf)
- **本项目可用处**。可作为相同起始背景与知识先验输入的强终点基线，分别测图先验与状态编码的增益。Results 将 PxMap、TxMap 描述为 proprietary relationship datasets，精确复现须另核验这些图的实际开放版本。多步真实处理顺序需要追加独立数据。作者给出公开代码，本次未运行。[原文 Results](https://www.nature.com/articles/s41587-026-03113-4) · [官方代码](https://github.com/valence-labs/TxPert)

### B3. DynaVelo

- **身份与年份**。Alireza Karbalayghareh 等，*Deep dynamical models of single-cell multiomic velocities predict loss-of-function and rescue perturbations in B cells*，Nature Biotechnology，在线 2026-10-21。[期刊原文](https://www.nature.com/articles/s41587-026-03348-1)
- **机制与实验证据**。用单细胞 RNA 与 TF motif accessibility 学习联合潜空间神经 ODE、解码速度和状态特异调控，可对模型进行 in silico perturbation。作者使用真实突变与双杂合小鼠验证预测，并对一组双突变进行 multiome 检验。原文将单时点观测支持的速度推断与生成轨迹连接起来。实际阅读摘要、模型及 perturbation/validation 相关章节，证据 P。[PMC 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13320785/)
- **本项目可用处**。它直接覆盖动态潜状态、模型内扰动与外部验证，创新比较必须包括这些接口。其速度及轨迹推断所使用的时间信息，与项目需要的真实暴露时段、洗脱和动作顺序应逐项对齐。数据及代码的进一步运行条件仍待执行阶段核验。[模型与 Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13320785/)

### B4. Celcomen

- **身份与年份**。*Celcomen: spatial causal disentanglement for single-cell and tissue perturbation modeling*，Nature Communications，2026-03-18，DOI `10.1038/s41467-026-69856-5`。早期预印本为 2024 年，正式期刊版属于本次 2026 范围。[正式原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13149852/)
- **机制与实验证据**。最大熵分布的细胞内与邻接细胞间耦合共享于组织，Simcomen 在固定部分表达后优化其余状态。命题 2 在指定分布族与假设下给出参数可识别性。生成迭代使用优化 epoch。验证包括合成恢复、跨样本一致性与真实 Perturb-map 对照。实际阅读命题、生成模块、主要验证与 Discussion，证据 P/F 范围沿用前一研究包。[原文 Methods、Figs. 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13149852/)
- **本项目可用处**。可借鉴观测约束对应的可识别对象与真实扰动验证。要进入动态头，应补充有物理时间和暴露定义的转移方程。关于定向 do-effect 的识别，需在其无向耦合与 causal sufficiency 假设外另行论证。[官方代码](https://github.com/Teichlab/celcomen)

### B5. Calibrated metrics

- **身份与年份**。Henry E. Miller 等，*Deep learning perturbation models can outperform baselines on calibrated metrics*，Nature Biotechnology，2026-10-01，Brief Communication。[期刊原文](https://www.nature.com/articles/s41587-026-03307-w)
- **机制与实验证据**。在 14 个数据集、18 种指标中，引入 positive control 与 dynamic range fraction，检查指标是否能识别可用的扰动信号。比较结果取决于数据的效应稀疏度、组合覆盖与所用指标，Norman19 加性基线尤其强。实际阅读 Main、校准公式及组合实验，证据 P。[原文 Fig. 1–2 与 Methods](https://www.nature.com/articles/s41587-026-03307-w)
- **本项目可用处**。可在保留预设程序误差和效用的同时，增加独立重复正对照与各指标的经验动态范围。效应加权方案须在训练或预设校准阶段锁定。动作收益要另用真实选择结果检验。

### B6. CellOS — 生物学 JEPA 的直接先例

- **身份与年份**。*CellOS: Learning a World Model of Cellular State through Joint Embedding Prediction*，bioRxiv，DOI `10.64898/2026.06.18.733163`，本次阅读 v2。它是 2026 年预印本，未核实到正式期刊接收。版本日期应以网页 version history 为准，本报告不以 DOI 日期推断 v2 发布日。[作者预印本 v2](https://www.biorxiv.org/content/10.64898/2026.06.18.733163v2.full)
- **机制与实验证据**。把同一细胞转录组构造成 expression-ranked 与 population-surprisal-ranked 两个视图，用 JEPA 对齐潜表示，并保留语言建模与 MoE 训练。§4 包括注释、整合及以统一下游模型比较嵌入的扰动预测。Discussion 明确说明尚未直接在扰动轨迹上预训练。实际阅读 §§3–5，证据 P。[原文 §§3–5](https://www.biorxiv.org/content/10.64898/2026.06.18.733163v2.full)
- **本项目可用处**。将 JEPA 应用于单细胞表示已有直接公开先例。项目可检验动作条件的跨时间目标是否提供增量，并拆开表示、规模、训练阶段与下游预测器的贡献。数据重叠和预训练来源仍需进一步核验。

### B7. PHAROS — 冻结预测器上的目标导向搜索

- **身份与年份**。*PHAROS: turning single-cell perturbation models into target-directed drug-combination screens*，2026 年 bioRxiv 预印本，DOI `10.64898/2026.09.08.749477`，本次使用 v1 及 PMC 原文。未把 PMC 收录作为同行评审接收。[预印本 v1](https://www.biorxiv.org/content/10.64898/2026.09.08.749477v1.full) · [PMC 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13622985/)
- **机制与实验证据**。冻结 STATE 预测器后，按 source-to-target 分布距离做两步搜索，并测量输入状态的支持度。外部组合实验提供回顾检验。文中明确比较顺序预测与由共同施加产生的实验目标，这里的数据条件需要按原文保留。实际阅读搜索方法、主要组合检验和 Discussion，证据 P。[原文 Open combinatorial search 与 Discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC13622985/)
- **本项目可用处**。目标导向的细胞动作序列搜索已有直接先例。项目要验证指定的真实先后处理与时间间隔，并用保留实验估计选择后悔值。作者提供软件和复现仓库，本次未运行。[官方代码](https://github.com/jbezney61/PHAROS) · [官方复现代码](https://github.com/jbezney61/PHAROS_reproduce)

## 4. 与当前模块的对应关系

下表是本次分析形成的实验交接，所有动作均需在已有独立留出数据或后续明确的实验协议中验证。

| 当前研究问题 | 最相关工作 | 可以直接形成的可证伪检查 |
|---|---|---|
| 状态压缩是否带够未来信息 | GRWM、InternVideo-Next、CellOS | 固定预测器和标签预算，比较当前 RNA、固定程序、学习表示及加入历史后的条件增益 |
| 外部知识是否改善动作预测 | TxPert、ThinkJEPA | 相同容量、相同处理前信息预算下比较知识特征，冻结其来源和时点 |
| 状态入口限制是否可跨环境复用 | Celcomen、DynaVelo | 同一动作入口在独立起点冻结，检验早期与延后读出以及允许坐标外的响应 |
| 多步误差来自状态还是转移 | GRWM、DynaVelo | 严格开环、真实中间态重启、按跨度直接预测三种协议对齐 |
| 空间组织信息有没有新增预测价值 | VirTues、Celcomen | 真实空间图、匹配重连图、距离和组成基线使用相同独立读出 |
| 世界模型是否真的有助选择 | EAWM、Sparse Imagination、PHAROS | 固定候选动作和目标效用，报告所选动作效果、最强固定动作与后悔值 |
| 简单基线强是否来自指标或数据覆盖 | Calibrated metrics、TxPert | 独立重复正对照、经验动态范围、组合覆盖，以及预先锁定的误差和效用 |

本次文献本身尚未提供能替代当前项目真实多步顺序数据的证据。项目既有 2/7 与 4/7 设计秩结果继续约束逐动作状态调制的解释。上述论文可用于定义更清楚的竞争基线和验证接口，实际可识别范围仍由项目的观测、分配和支持度决定。该判断承接前一包的原始诊断。[前一研究包](../2026-12-01-celcomen-mechanism/REPORT.md)

## 5. 原始来源与旧包修正

旧研究包中的 PHAROS 链接原使用 `10.64898/2026.09.08.754795`。本次按完整题名检索得到的作者原文为 `10.64898/2026.09.08.749477`，其 Code availability 与 `jbezney61/PHAROS`、`PHAROS_reproduce` 一致。本文与前一研究包均已采用核对后的 DOI。[作者原文及 Code availability](https://www.biorxiv.org/content/10.64898/2026.09.08.749477v1.full)

前一包提到 State 正式发表与图 5，本次未完成其期刊版逐节重读，故未将其计入本轮 7 篇生物学主体。这里保留原包已有证据的位置，避免把摘要发现升级为全面全文核验。[前一研究包 §6](../2026-12-01-celcomen-mechanism/REPORT.md)

## 6. 检索记录、来源限制与停止依据

本次使用 lit-survey 技能执行定向核查，实际工具为 `web.run` 搜索、打开原文与书目核验。按现有授权仅写本报告，未下载数据、安装环境、训练或执行仓库代码。此前已读该技能，本轮复用其定向最多三轮边界。实际继承当前工作者配置，未声称重新切换模型。

| 轮次 | 主要实际检索式 | 得到的增量 |
|---|---|---|
| 1 | `site:openaccess.thecvf.com CVPR2026 world model latent action`，`site:openreview.net ICLR 2026 world model latent`，`2026 virtual tissue perturbation model paper`，`2026 virtual cell perturbation model Nature Methods` | 建立官方会议、组织与扰动候选 |
| 2 | `site:proceedings.iclr.cc "From Observations to Events"`，`"Sparse Imagination" "ICLR 2026"`，`"ThinkJEPA" site:neurips.cc`，各生物学完整题名 | 确认 CVPR、ICLR 和 NeurIPS 身份，期刊在线日期与 DOI |
| 3 | 完整题名与 `Published`、`Code availability`、`CellOS Joint-Embedding`、`PHAROS 2026.09.08`，并读取前一研究包 | 核对阅读边界、版本、用途、PHAROS 错链与项目接口 |

部分出版社 `open` 请求被重定向至 Nature 身份服务并失败。已用同一出版社可读的原文搜索索引、PDF 与相同文章 PMC 补齐指定章节。它们仍是原始来源，逐篇阅读范围据此标为 A/P。ICLR 单篇活动页和 NeurIPS poster 页有 robots 限制，ICLR 身份改由正式 proceedings 确认，NeurIPS 仅声明官方目录收录。未绕过登录或验证。

早期发现中的 DeltaWorld 与 *A Frame is Worth One Token: Efficient Generative World Modeling with Delta Tokens* 是不同题名。本文用可核实的 GRWM 等五篇完成核心覆盖，未把这两个题名混用，也未依此添加未经核验的数值。一次推测的 CellOS arXiv 地址返回 404，已弃用，正式记录只使用作者 bioRxiv DOI。

本次覆盖面已达到每个方向至少四篇，并包含真实组织原文及三个会议的官方来源。停止依据为指定问题已形成可追溯来源与三轮定向边界。它是一份定向证据交接，完整 2026 领域图谱、全部施引网络、逐仓库可运行性、数据分割索引及数值复现尚待后续特定任务核验。
