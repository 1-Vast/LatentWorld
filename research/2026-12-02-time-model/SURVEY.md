# 时间建模的跨领域证据

检索日为 2026-12-02，先于本轮模型拟合。沿四条路径做两轮主题检索，再查指定论文 Methods、固定源码、与实验直接相关的数据页：快照排序和速度；时间窗群体转移；不规则观测、临床登记和系统辨识；视频预测及控制。以下 33 项按时间信息来源去重。重点核对 DynaVelo 的原文与源码、Waddington-OT 的取样设计、scChronos 的缺失时点任务及 Latent ODE 的输入边界；其他条目为原文摘要、方法介绍或材料页级筛查。此为面向架构选择的宽范围调研，未做系统综述式穷尽、作者结果复现或跨论文榜单合并。

|论文或方法|时间信息与对本项目的含义|
|---|---|
|1. [DynaVelo](https://www.nature.com/articles/s41587-026-03348-1) | 从同一快照的 RNA 和 motif 推断 Beta 潜时间，速度方向、联合重建和先验共同限制解。看得到终点时的后验推断可以解释观测，未来预测必须从起点重新定义接口。|
|2. [Diffusion pseudotime](https://doi.org/10.1038/nmeth.3971) | 从指定根和扩散连接建立顺序；分支和根的选择改变解释。|
|3. [Palantir](https://www.nature.com/articles/s41587-019-0068-4) | 进度和终末命运概率并存；相同进度可有不同未来。|
|4. [scVelo](https://doi.org/10.1038/s41587-020-0591-3) | 利用剪接动力学补充方向；动力学假设、基因覆盖影响时钟适用范围。|
|5. [MultiVelo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10246490/) | 可及性和表达可存在异步/时滞；同一个全局时钟不必解释所有模态的响应。|
|6. [dynamo](https://pmc.ncbi.nlm.nih.gov/articles/PMC9332140/) | 从速度估计连续向量场；代谢标记可提供额外时间信息。适于检验局部导数。|
|7. [RNA velocity unraveled](https://pmc.ncbi.nlm.nih.gov/articles/PMC9499228/) | 对动力学和推断假设作数学审查；排序、方向、速率须分别标定。|
|8. [Waddington-OT](https://pmc.ncbi.nlm.nih.gov/articles/PMC6402800/) | 有实际采样日的群体快照，用运输估计邻时点联系；没有逐细胞后继标签。密集时点适合检验插值和跨步。|
|9. [TrajectoryNet](https://proceedings.mlr.press/v119/tong20a.html) | 连续流拟合多个时间切片；中间路径还取决于代价和正则。|
|10. [LineageOT](https://www.nature.com/articles/s41467-021-25133-1) | 谱系约束减少可行运输方案，可用于检查纯快照路径的歧义。|
|11. [PRESCIENT](https://www.nature.com/articles/s41467-021-23518-w) | 从群体时间序列学习随机动态；群体生成、细胞命运和干预预测需要不同验证。|
|12. [scNODE](https://pmc.ncbi.nlm.nih.gov/articles/PMC11373355/) | 隐空间 ODE 面向缺失和未来时间点的分布；适合作为具有同等输入的候选方法。|
|13. [CellRank 2](https://www.nature.com/articles/s41592-024-02303-9) | 实验时间、伪时间和速度等可提供不同的转移证据；没有某项观测时维持其缺失语义。|
|14. [moscot](https://doi.org/10.1038/s41586-024-08453-2) | 时空或多组学运输可引入多个弱对应；运输计划的存在不能证明细胞搭档唯一。|
|15. [ARTEMIS](https://pmc.ncbi.nlm.nih.gov/articles/PMC12261462/) | 用随机桥和编码器估计群体分布演化；桥接两个实测边际和单向外推是不同任务。|
|16. [Gene-Chronos，2026](https://doi.org/10.1093/bib/bbag469) | 预训练表征上的发育时间估计；适合作年龄读出比较，年龄误差不能代替未来 RNA 误差。|
|17. [scChronos，2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13722282/) | 根据上下文和指定目标时点预测缺失群体；验证有无右侧上下文是公平比较的前提。|
|18. [MIOFlow 2.0，2026 预印本](https://arxiv.org/abs/2603.22564) | 将随机动力学、增长和空间因素纳入快照建模；需要区别组成改变与单细胞加速。|
|19. [Biological temporal data dynamics，2026 预印本版本](https://pmc.ncbi.nlm.nih.gov/articles/PMC13119304/) | 提出可迁移隐动力学和解码推演；跨域评价应公开那些目标域校准数据可用。|
|20. [Latent ODEs](https://proceedings.neurips.cc/paper_files/paper/2019/hash/42a6845a557bef704ad8ac9cb4461d43-Abstract.html) | 根据带时间戳的稀疏历史推断状态，再积分到实际查询时刻；历史编码与未来传播可分开。|
|21. [Neural CDEs](https://arxiv.org/abs/2005.08926) | 不规则历史的插值路径驱动状态；预测时可用的控制路径必须限于已知日程。|
|22. [GRU-ODE-Bayes](https://proceedings.neurips.cc/paper/2019/hash/455cb2657aaa59e32fad80cb0b65b9dc-Abstract.html) | 在观测间传播，收到新观测再更新；开环测试必须禁用未来更新。|
|23. [GRU-D](https://www.nature.com/articles/s41598-018-24271-9) | 缺失掩码和距上次观测间隔本身携带信息；测量密度也可能成为混杂。|
|24. [Neural Flows](https://arxiv.org/abs/2110.13040) | 直接参数化按时间查询的流，减少常规微分方程求解依赖；需单查多步合成。|
|25. [Neural Laplace](https://proceedings.mlr.press/v162/holt22a.html) | 使用变换域参数化按时查询的动态；不规则时刻可以直接评价。|
|26. [Time2Vec](https://arxiv.org/abs/1907.05321) | 学习线性和周期时间坐标；编码器本身不提供生物时间监督。|
|27. [纵向流形轨迹配准](https://proceedings.neurips.cc/paper/2015/hash/186a157b2992e7daed3677ce8e9fe40f-Abstract.html) | 群体轨迹与个体时间变换分开；未知起点偏移和个体速率需要重复观测或外部锚点。|
|28. [未知时间原点的纵向标志物配准](https://pmc.ncbi.nlm.nih.gov/articles/PMC10530746/) | 事件起点不一致时，相对共同参考的偏移很重要；不应把所有人或培养的生物起点强行定齐。|
|29. [DMD with control](https://arxiv.org/abs/1409.6358) | 状态和外部输入分别进入系统辨识。干预切换时保留切换时刻，动作不能编码成发育年龄。|
|30. [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) | 隐动力学用于多步规划；只看单步不足以验证中间预测状态能否复用。|
|31. [TD-MPC2](https://arxiv.org/abs/2310.16828) | 在控制序列下比较隐空间滚动；可借鉴动作和预测跨度接口，但模拟器的重复轨迹条件并不存在于破坏性测序中。|
|32. [V-JEPA 2](https://arxiv.org/abs/2506.09985) | 视频学习加交互数据做动作条件预测；视频帧本身有先后和间隔，比静态 RNA 的监督更强。|
|33. [LeWorldModel，2026 作者稿](https://arxiv.org/abs/2603.19312) | 像素隐预测与稳定表示训练；值得借鉴表征和转移的独立检查。|

## 18 项数据源及时间语义

“可用”划分为本轮使用、本地已有、官方元数据核验和只适于外部方法检验。未下载非必要的大型、受控或许可证限制数据。不同 GEO 子库、模拟器环境和视频本身不构成独立生物重复。

|数据|时间单位和独立单位|适用及限制|
|---|---|---|
|1. [Cuomo iPSC](https://doi.org/10.1038/s41467-020-14457-z)|采样日；供体×培养实验的群体历史|本轮开发与留出。0、1、2、3 天，适合固定间隔、来源分组和三步推演。|
|2. [Jerber iPSC](https://doi.org/10.1038/s41588-021-00801-6)|实际发育日，供体及混合培养池|本轮开发与留出。11、30、52 天，两段时长不同。|
|3. [重编程 GSE115943](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115943)|天和部分日；采样窗、培养条件、批次|本轮独立方法确认。原始 H5 有 C1/C2、Dox、serum、2i 以及非数字 iPSC 参照；两个制备编号不提供逐细胞匹配。|
|4. [重编程 GSE106340](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE106340)|实际采样日、重复测量库|本地另一套表达矩阵及原始计数；勿与同项目的稠密系列合计为独立实验室。|
|5. [果蝇胚胎 GSE190149](https://pmc.ncbi.nlm.nih.gov/articles/PMC9371440/)|采集时间窗，早期窗口重叠；RNA/ATAC 来自分开的核|适合区间删失和独立测量检验；神经网预测年龄不是物理真值。已有本地实测面板。|
|6. [scTIE GSE223041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE223041)|培养日 2、4、6；同核 RNA/ATAC|同一时刻配对，跨日独立取样；可测未知晚期泛化。|
|7. [LARRY GSE140802](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140802)|离散天、克隆条码|用于命运及配准方向，克隆共享祖先，非连续追踪同一细胞。|
|8. [cHSPCTrack GSE334867](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334867)|培养时间、克隆及细胞因子环境|本地有作者 metacell；可检验分支/条件效应，不能将克隆内成员当独立供体。|
|9. [斑马鱼发育图谱](https://kleintools.hms.harvard.edu/paper_websites/wagner_zebrafish_timecourse2018/mainpage.html)|受精后小时、胚胎批次|用于阶段窗和分支；项目已有 scNODE 派生资料，须核对每个时刻可见上下文。|
|10. [MCF10A 活细胞 ERK](https://zenodo.org/records/7808385)|分钟、真实轨迹和定时输入|已有本地时间、细胞轨迹、输入日程；适合独立区分动作和发育时间。传感器读数不能代替 RNA。|
|11. [Tabula Muris Senis](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132042)|月龄、不同动物和组织|适合估计年龄外推，缺同一动物跨年龄连续测量。|
|12. [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/)|不规则 ICU 采样，病人|可检验时间掩码和更新机制；住院时间和潜病程需分开。|
|13. [MIT-BIH ECG](https://physionet.org/content/mitdb/1.0.0/)|信号采样时钟和标注心搏，记录/受试者|适合周期相比绝对秒数的数值核验，不能证明细胞发育近似周期。|
|14. [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php)|带时间戳的传感器帧，驾驶序列|检验连续轨迹重采样；同序列相邻帧不得跨训练测试划分。|
|15. [nuScenes](https://www.nuscenes.org/nuscenes)|传感器时间、场景、关键帧|异步观测和真实时钟，适合检查多模态测量时差。|
|16. [EPIC-KITCHENS-100](https://epic-kitchens.github.io/2020-100)|视频时间及动作片段，录像/参与者|事件起止不等于恒定步长；适合评价跨片段时间编码。|
|17. [DeepMind Control Suite](https://github.com/google-deepmind/dm_control)|模拟物理步长和动作事件，重置轨迹|用于验证刻度等变性和动作时钟；可重复状态是生物资料通常缺少的优势。|
|18. [UCI 家庭用电](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)|实际日期、分钟，单一家庭|周期、缺失、历时基线。大量分钟不能充当大量独立个体。|

**对本项目的启示。** 无根快照只能说明状态几何；方向参照可以定向，实测间隔或外部锚点才有速度单位。不规则时序研究建议把时间戳、观测更新和控制路径分开；配准研究建议把个体进度与共同历时分开；世界模型研究要求用自身状态续推。实验应比较日程均值、完整 RNA、相同信息预算的直接终点读出和潜进度增益，并区分训练库见过的日程与全体训练库均未出现的时点。上述文献是候选思想来源；跨领域文献的数据表现不计入本项目的实测证据。

共 51 个目录条目。公开端点批量取回其中 39 条的来源或标识信息，余下 12 条在机器回执中标为未取得元数据，保留论文或数据所有者的链接供单项核对。所有条目均未被当作同预算复现实验。原始来源记录同时注明获取方式。[逐条机器回执](source_records.json) · [核查脚本](source_audit.py)
