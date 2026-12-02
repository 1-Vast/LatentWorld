# 三项三十轮研究与本轮分支检验的关系

既有研究先约定误差归因、真实分支差、潜时间与模态增量三项各十轮，再另行约定姐妹克隆和四供体多组学补充试验。在本轮方案冻结前，项目已报告过 A375 的历史评分。本轮十五轮只计 sci-Plex3 开发集上的分支差校准，冻结后再评分留出母体和 A375 两个编号。既有三十轮、两项补充和本轮 WOT 核查均独立记账。 [既有报告](REMOTE.md#接收的三项研究) · [既有协议](REMOTE.md#接收的三项研究) · [本轮协议](PROTOCOL.md)

|既有源报告的口径|与本轮的关系|
|---|---|
|**编码、转移与读出。** Jerber 同一个分阶段解码器在输入实测终点编码和预测终点编码时，留出 RMSE 分别为 0.04931 和 0.11664。Cuomo 先平均两个种子的预测向量，再对留出实测 RNA 评分，冻结融合为 0.09677，同信息最佳直接位移岭为 0.10247。|Jerber 的实测终点编码是读出诊断的额外信息。Cuomo 指标把相邻一步和首端开环终点等权汇总。既有模型为 16 维低秩转移配阶段解码器，本轮为冻结 Stage 2A 药物模型加分支差读出，使用两臂各自标准化后相减的 RMSE。 [Cuomo 原研究](https://doi.org/10.1038/s41467-020-14457-z) · [Jerber 原研究](https://doi.org/10.1038/s41588-021-00801-6)|
|**实测姐妹克隆分支。** 八个留出克隆从共同 D2 开始，直接预测两臂 D6 差为 0.6837，开环经过预测 D4 为 0.6891，开环逐克隆胜出 3/8。三个有双臂实测 D4 的留出克隆，正确重启为 0.6064，穷举其余克隆 D4 后的均值为 0.7212。报告另有单次循环错换 0.7439。|实测 D4 重启对比读入同一克隆或其他克隆的中间 RNA。A375 的重启读取本编号实测中段，错换对照保留 NC 并交换两编号的预测变化。两个设计的额外测量、交换对象和独立单位各异。GSE100521 的无第二处理 RNA 采于末段，属于同期诊断参照。 [姐妹克隆原始数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4185644) · [供体原始数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100521)|
|**未见起始日与附加模态。** WOT 人为抽掉训练中间日后，Dox、2i、serum 最近阶段 RMSE 为 0.20036、0.16432、0.19201，RNA Beta 进度为 0.16621、0.13658、0.16094。CD34+ 三时距等权的留一供体 RNA、加组成、再加本人源窗 ATAC 为 0.15762、0.15824、0.15839。|删日检验回答时间内插。既有 B 项另用同一 WOT C1/C2 的共同 D8 和后续 2i 减 serum 检验分支，本轮 WOT 继续复用原面板并单列日 9 两臂作为一次支持，给定晚期时点算分。多组学试验按供体和日期匹配互斥 RNA 与 ATAC 核，从作者二值峰检测层汇总源窗，读出为真实未来 RNA。果蝇两份同窗 RNA 共用一份 ATAC，在固定线性分支差中抵消共有偏移。本轮药物预测只读 RNA 与既定动作。 [WOT 原始数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115943) · [人 CD34+ 原始数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE305370) · [果蝇原始数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE190149) · [本轮 WOT 协议](WOT-PROTOCOL.md)|

既有研究共用七个数据来源，分别是 Cuomo、Jerber、GSE100521、WOT、LARRY 姐妹克隆、果蝇和人 CD34+。Jerber 在误差归因和时间或组成试验中复用，WOT 在培养分支和时间试验中复用。A 项按培养实验或供体留出，两个种子用同一批真实终点。GSE100521 有 12 位供体，LARRY 以克隆划分且可能共享文库，WOT 有两批制备，人 CD34+ 有四供体。不同目标上的七个来源共同提供这些分项证据，分支差的独立单位以各来源内实际留出的供体、克隆或制备批次为准。 [既有数据与模态记录](REMOTE.md#接收的三项研究)

## 复核范围与服务器入口

主报告的 373 项由 64 项 A 读出、4 项误差恒等式、10 项 A 的附加强直接对照、61 项 B 分支、200 项 C 指标、18 项克隆分支和 16 项克隆末端组成，最大重算差为 4.44×10⁻¹⁶。多组学的 120 项为三个时距各四个供体留一折及一个近邻对留出、每折八个参照，最大差为零。两部分合计 493 项数值检查。另有 36 个参数数组从磁盘载入后的 9 组完整预测复算，最大逐元素差为 1.88×10⁻¹³。计数按评分检查项，独立单位见上文。 [主复核回执](results/prior-study-verification.json) · [多组学复核回执](results/prior-multiome-verification.json) · [读出复算回执](REMOTE.md#接收的三项研究)

归档脚本从预测 NPZ 与独立实测终点重算。主脚本还读 `project/research` 内历史架构预测、Stage 2A 发育数据和 Cuomo、Jerber、果蝇与 WOT 面板。多组学脚本读 `multiome.npz`、`multiome-pred.npz`、`multiome-test.json`、切片哈希回执及 `multiome-source/` 的 12 份切片。原始权重和逐基因预测留服务器。发布克隆若只收录本轮资料，既有脚本和精确回执可在下列服务器原目录查看，数据设计可查表中各原始研究。 [原始服务器产物索引](REMOTE.md#接收的三项研究)

```sh
cd /root/autodl-tmp/lcw_three_tests_20261202a
export PYTHONPATH="$PWD/deps-official:/root/autodl-tmp/lcw_server_rollout_20261201/deps"
export LW_RESEARCH_ROOT="$PWD/project/research"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/root/miniconda3/bin/python -B verify.py
/root/miniconda3/bin/python -B multiome_verify.py
```

若需重新生成归档，以同一环境运行 `remote_replay.py` 和 `archive_readouts.py`。多组学派生面板从归档切片用 `multiome_panel.py` 生成，再运行 `multiome_test.py` 与 `multiome_verify.py`。这些入口会在既有研究目录写出派生文件，复核已有结果可直接运行上面的两条命令。 [原始重跑说明](REMOTE.md#接收的三项研究)
