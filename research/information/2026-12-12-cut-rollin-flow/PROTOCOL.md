# 共享核和预测中态训练协议

## 模型与归因

ERK 的有限状态空间由训练折的高度四分位×斜率二分位得到。DLA 使用四个训练侧冻结标记门构成十六态。每个动作的持续传播为 \(pP_a(t)=p\exp(tQ_a)\)。\(Q_a\) 非对角只允许改一个状态位，边速率在 [0,2]，对角为负行和。故一次保存的合法状态能接任意给定动作字符串，同动作的时间组合为半群。状态依赖版本允许某一位的翻转率受其他位影响，旧乘积核是其受限形式。二者实际自由度与训练目标不同。旧核用于强基线，四项新增消融才是同容量的机制比较。

普通前段目标为一步真实快照平方差。切前流匹配版本先把每份观测向均匀分布混入 \(10^{-4}\)，再把 \(x,y\) 的平方根在单位球面上连接。令 \(\theta=\arccos(\sqrt x^\top\sqrt y)\)，在一个时间单位内设
\[
 \gamma_s=\frac{\sin((1-s)\theta)\sqrt x+\sin(s\theta)\sqrt y}{\sin\theta},
 \quad p_s=\gamma_s^{\odot2}.
\]
用六点 Gauss–Legendre 求积计算 \(\int_0^1\|p_s Q_a-\dot p_s\|_2^2\,ds\)，端点相近时用极限。实测端点约束群体快照，选定的中间路径仅为训练目标，不能当作实测滑动时间或逐细胞匹配。这里是概率切向量上的有限维流匹配，模型生成时仍可用真实时钟积分。常数生成元不能普遍精确实现人为选定的曲线。此初步比较没有覆盖条件流匹配、自由时变核或大规模神经流。[Flow Matching 原文](https://arxiv.org/abs/2210.02747) · [离散路径流匹配](https://arxiv.org/abs/2412.03487)

后段保持真实快照误差和监督总权。基线只从真实切点读后段。联合版本每个后段标签损失的一半来自实测切点，一半来自同一核推进后的预测中态。跨段后段误差可反传入前段。率惩罚、可用数据、状态拓扑、时距、分支读出保持一致。按每个动作端点组等总权，联合训练由相应实测切点拟合初始化。确认是否保存了个体信息时测试跳过前段、换用源平均起点、完全观测替换及坡度反转。从可见历史产生一个中态，后续动作只进入推进。旧乘积核先在原核上求高度商空间，数值复核所有 4 步动作序列与原高度读出的一致性。高度与斜率边缘保持、联合打散是单速率试验的额外固定输入对照。[预测状态原文](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)

单速率试验复用旧斜率生成元。三个校准版本分别增加原高度速率的缩放、根据斜率从当前高度推邻格、采用相反方向推邻格，全部具有正概率连续时间核。速率在 0:0.01:1 上选使源日×阶段中的最差真实一步收益最大者，同分取较小。选参全程不读动作后的标签。分别用新核只预测前段和同时用于后段继续处理。比较后段时若两臂用不同事实切点，把模型量相减得到起始组组成不平衡项；这只用于诊断来源。共同缓存预测的开环误差用同一实测后段评分。总误差相对跳过的平方变化可精确拆成预测漂移平方与跳过误差交叉项。

## 真实数据与独立单位

- ERK 使用 Ram MCF10A 的三个整实验日。每外折 10 ng/ml 的其余两日拟合，目标日的 10 和 1 ng/ml 使用同一套冻结阈值及核。切点前两小时的实测窗用于训练前段；1/2h 事实后段用于拟合，3/4h 未进入任何拟合。孔内细胞仅形成群体频率，测试阶段使用两事实臂各自等孔的平均起点，再等臂混合形成共同输入。动作是继续原条件或加入 MEK 抑制剂。主读出是高 ERK 和最高四分位的比例；坡度另作同一报告器的独立查询维度。这里的留出是时距和剂量，未声称未见动作序列的泛化。[原实验与蛋白登记](https://doi.org/10.1038/s41467-025-58348-7) · [图谱面板预处理](../2026-12-11-observation-constrained-transition/PROTOCOL.md)
- DLA 使用官方固定 44 文件样本及 MD5。两个日期整日交换训练与验证，训练日期也封存同方向换药的 D5/D6。每个日期和条件的 A/B 先等权平均。D3 前态推进一天至 D4，同一预测中态接两种 0/500 nM SAG 后续路线，评分 D5/D6 四象限支路差。三个不在主读出中的联合标记另核验。仅有一个切点后换药机会。未验证第三动作或以同一细胞作反事实比较。[DLA 原始注册](https://doi.org/10.25418/crick.29155280.v1) · [逐文件清单](../2026-12-11-landscape-finite-horizon/DLA_FIGSHARE_29155280.json)
- Strober 心肌沿用已登记的 19 个真实供体群体 RNA 轨迹，冻结来自约 109 万 Tabula Sapiens 静态细胞的外部协方差。在匹配输入基因上的子矩阵取前八个标准化主轴，读出只拟合不相交的基因集。每次整供体留出，阶段均值、RNA 读出和时间演化只用其他供体的 D0、D1、D3、D5。D1 状态开环推进两天生成一次 D3，然后续推 4 和 6 天至 D7/D9。D7、D9 的真实 RNA 完全封存在拟合和阶段均值之外。通用阶段参照由训练 D3/D5 向外线性延伸。评分侧再扣除同日全部留出供体的平均误差，以评价差异。用按轴衰减的稳定连续流，概率空间的球面路径并不适用，匹配直线段速度的平方积分作为流匹配对照。强对照含纯阶段、只以同评分基因保留起点个体差的上限式静态对照、同输入按时距训练的岭直达并外推、同核跳过及换入一个合法源供体起点。后者是错输入诊断，不以它选择模型。实测 D3 替换仅在观测模式。此处没有动态干预或单细胞身份。[公开时序](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122380) · [冻结图谱指纹和资料](../../shared-hidden-state/2026-12-11-rollout-supervision/RUN.md)

## 远程复算

工作目录 /root/autodl-tmp/lcw_cut_rollin_flow_20261212。所有训练、推理和全量预测留在该工作区。如下用既有数据和脚本依赖复跑。

```bash
cd /root/autodl-tmp/lcw_cut_rollin_flow_20261212
D=/root/autodl-tmp
F=$D/lcw_ap1_branch_memory_20261211
R=$D/lcw_branch_predictive_flow_20261211/ekar_source/panel
S=$D/lcw_landscape_finite_horizon_20261211/source/figshare
O=$D/lcw_observation_constrained_20261211/runs/erk
T=$D/lcw_transport_schedule.IkdvGUPf/locked/heart.npz
A=$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz
export PYTHONPATH=$D/lcw_observation_constrained_20261211:$D/lcw_response_balanced_20261211:$D/lcw_landscape_finite_horizon_20261211:$D/lcw_fish_probability_kernel_20261211:$F:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/miniconda3/bin/python
$P -B evaluate.py "$R" "$S" runs/check/final
$P -B gate_probe.py "$R" "$O" runs/check/gate_final
$P -B rna_probe.py "$T" "$A" runs/check/rna
$P -B verify.py runs/check "$O" > runs/check/verification.json
diff -qr runs/final runs/check/final
diff -qr runs/gate_final runs/check/gate_final
diff -qr runs/rna runs/check/rna
cmp runs/verification.json runs/check/verification.json
sha256sum -c archive.sha256
```
