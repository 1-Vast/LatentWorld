# 方法与复算

## 假设与固定机制

源独立培养能提供事实切点群体 \(p_g\) 和同动作终点阳性率 \(y_g\)。对一个动作、时距及读出，令
\[
\mathcal V=\{v\in[0,1]^J:\ y-\tau\le Bv\le y+\tau\},\quad B_g=p_g^\top .
\]
各事件单独声明一个有界线性后向读出。多个事件分别相容，并不保证存在同一个多分类转移核同时拟合全部事件。若概率受差异生长、消失和取样门槛影响，这个线性读出需要额外验证。

每段先冻结共享核的 \(pP_a\)，再选择 \(K\) 个现有原子。比较采用同一贪心支持，支持按冻结核的多查询均方匹配确定。对正权 \(w\) 及位移 \(d=E_Iw-p\)，求所有声明的当前、未来和两个动作差值读出的最大 \(|d^\top v|\)。两个动作的容许集各用自己实测组，差值用两集合的笛卡尔积，从同一缓存出发。每次用 LP 在真实约束和概率盒里找最坏读出，再加入主 LP。当前输出和冻结核读出也进入约束。直到分离上界和主 LP 值差不超过 \(2\times10^{-7}\)。这是固定支持下的数值证书。贪心支持没有全局最优保证。

单事件区间上界有等价对偶
\[
\sup_{v\in\mathcal V}d^\top v=
\min_{c}\left[c^\top y+\tau^\top|c|+
\sum_i(d_i-(B^\top c)_i)_+\right],
\qquad \inf d^\top v=-\sup(-d)^\top v .
\]
若无培养约束，且 \(\sum d_i=0\)，事件读出最坏误差为 \(\|d\|_1/2\)。本轮概率盒控制和候选共用同一支持。它隔离源培养标签的作用，未另选一份 top-K 支持。输出也比较平均匹配、最差固定读出、轮换源培养的响应残差和完整状态。残差轮换保留冻结核和原残差尺度。容许半宽取源数据内冻结核的最大残差；FISH 再与两半细胞输出差的半数中位数取较大者。这样冻结读出可行。半宽属于开发估计，缺少未见培养上的保证。精确刻画的是给定容许集上的压缩误差，真实读出落在集合内仍须验证。兼容性诊断另计算所有概率读出的最小统一容许半宽。

## 数据、时间和评分

- WM989 FISH 沿用已核实的六个独立培养、每个培养五个物理孔，证据见 [去重和已知协议](../../multistep-intervention/2026-12-11-fish-probability-kernel/PROTOCOL.md)。外层留一培养，训练确定三渠道切点阈值，八态为联合高低。第 3 天读取切点，第 17 天评分 D→V、V→T、D→T。只向模型提供实验实际存在的路线和所需动作，不构造 V→V。另整条封存 D→T 或 V→T，两个不同读出分别评价新路线，三个模式共享培养。三标记均值共高表达受压缩约束，三标记全高只用于末端评分。由于没有逐培养 D0，此面板只验证实测切点继续推进。两半样本仅用于估计孔内误差尺度，实验自由度按六个培养报告。
- MCF10A EKAR 固定三个有实验编号的日期、两个剂量各 15 孔。源剂量 10 ng/ml，冻结参数迁移 1 ng/ml，两个剂量共享每次日期留出。沿既有预装载数据的同板预刺激参考归一化，保留原始技术缺失。第 149 帧为动作边界。以此前 5 帧水平、前后两个 5 帧窗的差值为坐标，在外层训练日切点估计四分位水平和中位斜率，构成 8 态。一个时间步 10 帧即 1 小时。开环从动作切点前 2 小时的观测开始，经自然核递推 2 小时，所有动作从该同一预测中态分支。实测更新直接用真实切点的等臂等孔直方图替换。后段动作核只读 1、2 小时的时间窗快照，后续 3、4 小时是真实时间留出。不同时点的状态输入在拟合阶段由孔内频率分别构成，未使用细胞之间的轨迹关联或时间排序以外的伪配对。两个后缀的实测分别汇总其事实孔。状态共有和实际两组的切点组成差异皆可能影响差值，不能作逐细胞反事实解读。
- Ram 的事实轨迹核验只在冻结核、阈值和权重后进行。每个留出物理孔用自己的切点压缩，按真实接受动作，在真实轨迹里估计切点各原子的实际结束阳性率。用压缩位移点乘估计的事实读出。缺乏轨迹支持的原子不评分。此路线检验真实读出变化是否落入源容许区间，按孔和日期解读。Fra-1 是源日末端群体另拟的固定蛋白读出，从未进入状态约束或转移训练。它只测末端分子读出，并与 3/4 小时 ERK 主评价分开。
- 用同输入的核岭直达学习 1/2 小时并外推 3/4 小时。另外按动作分别拟合 1、2 小时的直达输出，两者的差做线性外推且投影回概率单纯形，或保持 2 小时输出作为强不变参照。跳过切点前两步、使用源平均起点均保留相同后段核。主 RMSE 在独立日期内先对两后缀、时距和读出形成实际分支差误差，再对日期等权。如果两类开环差分的差异只来自完整预测的误差交互，不归因于压缩改变的信息。这是开发数据上的对照，尚无新培养验证。[原 Ram 时间协议](../../multistep-intervention/2026-12-10-ekar-branch/PROTOCOL.md) · [时间和跳过控制](ERK_TIME_CONTROLS.csv)

## 远程复算

工作目录 /root/autodl-tmp/lcw_observation_constrained_20261211。正式归档位于 runs/fish、runs/erk 与 runs/controls。原始培养工作簿和轨迹留在服务器的既有来源目录，完整权重和预测只在服务器。

```bash
cd /root/autodl-tmp/lcw_observation_constrained_20261211
D=/root/autodl-tmp
F=$D/lcw_ap1_branch_memory_20261211
S=$D/lcw_branch_predictive_flow_20261211/ekar_source/panel
export PYTHONPATH=$D/lcw_response_balanced_20261211:$D/lcw_fish_probability_kernel_20261211:$F:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/miniconda3/bin/python
$P -B fish_probe.py "$F/sources/main_source.xlsx" "$F/fish_workbook_audit.json" runs/check/fish
$P -B erk_probe.py "$S" runs/check/erk
$P -B time_controls.py "$S" runs/check/erk runs/check/controls
$P -B verify.py runs/check "$F/sources/main_source.xlsx" > runs/check/verification.json
diff -qr runs/fish runs/check/fish
diff -qr runs/erk runs/check/erk
diff -qr runs/controls runs/check/controls
cmp runs/verification.json runs/check/verification.json
sha256sum -c archive.sha256
```
