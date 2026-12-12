# 架构判断的证据与复核路径

配合[架构结论](POSITION.md)和[四臂主实验](POSITION_TRIAL.md)阅读。2026-12-12。所有涉及矩阵或完整预测的复核均在获授权的远程目录完成。此轮调整证据解释与实验设计，生产模型配置和已有权重不改动。

## 哪些是已有结果，哪些是本轮新增

| 来源 | 本次操作 | 限制 |
|---|---|---|
| [已有四阶段复跑](evidence/scale_official.csv)、[等更新预训练](PRETRAIN.md)、[逐种子计分](evidence/scale_scores.csv) | 对 61、419、2053 三个种子分别计分，再取 RMSE 的算术平均。取原始 log1p CP10k 口径 | 与发布时的短预算历史 z 分数分列。原 64 轴是历史选择。语料、标定和覆盖一起变动，无法把差异单独归给规模 |
| [K 学习门](channel.py)、[历史](evidence/ktransfer_paired.csv)、[后续三项](evidence/knew_paired.csv) | 核对逐研究共同有效行和相对误差，重算等研究平均，核对历史家族汇总。K 的三个种子先平均预测再算分 | [原筛查](fresh.py#L91)针对 G。对 K 和固定半权重的历史解释为探索性。研究内窗口高度相关 |
| [固定半权重重放](HALF.md) | 既有封存的 45 和 55 个文件级案例，逐项核对归档、更换核参数、精确编译。两次独立计算后 [154 个文件一致](evidence/fixedhalf_reproduction.json) | 案例包含不同坐标、拆分或同队列重复，无法作为独立研究计数。100 个文件级案例均未触发风险估计不足的退路。直接斜率比较只对配对支持定义 |
| [延迟臂既有预测](GRAM.md) | 本轮直接读取七个整线折的预测，分别还原盲推与重启尺度，复算端点、药对、首选与遗憾。新增固定平均为事后评分对照 | 每套方法按种子先平均预测。同一细胞系内的日期、平板和相位重复，均不增大独立样本量。重启是一套额外观测预算 |
| [四臂分配表](evidence/placement_menu.json)和[缺失检查](evidence/placement_coverage.json) | 核对源文件摘要、板孔唯一性、同一菜单的四臂存在性、原始测量缺帧和三折隔离。两份远程输出逐字节比对 | 本轮没有用这些结果训练四臂模型，也没有计算四臂实际优选。作者原始记录已接受追踪与配准筛选 |

历史预训练档案保留 512,153 组、8,194,448 个可用细胞位点，另有 12,693 条未成完整组的记录被排除。[语料核对](evidence/scale_archive.json)。每次训练 8,192 步、每步 64 组、每组 16 个细胞，抽样允许重复，访问量与唯一覆盖量有别。[计分条件](evidence/scale-eval.md)在两臂保持不变。Jerber 使用处理前群体，单段扰动包含同期对照。A549 链条为同药维持。上述数据并未组成一个从自然发育到连续换药的实测轨迹。

## 延迟暴露的独立复分

[日程采样](chronos_arms.py#L94)和[输入构造](gram_inputs.py#L17)固定每组两种起效时点、一个对照与五候选。盲推从早启动前 6 小时的状态开始，包含当时可用的较早测量。延迟组五个候选共享的是等待期。已早启动的臂不能在延迟组切点继续当未处理对照。重启使用延迟启动前 10 小时和 4 小时的读数，重新确定输入起点，并只拟合延迟组，因而训练构造也变了。

[复分程序](placement_evidence.py)不调用拟合或预测函数。它用每折已有输出，恢复同一增长尺度并以相应载体对照作差。中态以延迟启动名义时刻计，五臂及对照一起算增长误差。该点作为测量标签，插值可能跨越名义启动时刻。终点为早启动后 96 小时，按相同终点时钟比较。每组十对的误差为

$$
R_{\mathrm{pair}}^2=\frac1{10}\sum_{a<b}\big[(\hat y_a-\hat y_b)-(y_a-y_b)\big]^2
=\frac{2\times5}{5-1}\frac1{5}\sum_a(e_a-\bar e)^2 .
$$

这里 $e=\hat y-y$。复分先按细胞系内菜单平均平方误差，再等细胞系平均并开方。每个已存方法都和[原表](evidence/gram_scores.csv)或[屏蔽浓度表](evidence/gram_masked_scores.csv)逐项复核中态、终点、首选命中、遗憾和上式，容差 $10^{-10}$。方向一致率按两两符号相同为 1、反向为 0、出现同分为 0.5。首选的并列按原计分约定，绝对容差 $10^{-10}$。改变数按原始菜单计，比较同预算内的完整转移和各变体。对拍结果见[6 文件核对](evidence/position_reproduction.json)、[各行摘要](evidence/placement_decisions.csv)、[输入散列与复算数](evidence/placement_evidence.json)。

- 完整转移与只关掉隐藏交互时首选都没有并列。0/47 是三个种子平均后的结果，不能据此宣称每个独立权重和每种暴露都不敏感。
- 4/470 指同一延迟时点不同药物的两两排序。旧表的 [timing_changed](evidence/gram_changes.csv) 指相同药物早晚两时点之间的方向改变，为 2/235。两个分母对应不同决策。
- [技术板一致性](evidence/gram_technical.json)中，同一条件两块板有 19/23 首选相同。改用[跨板测量](evidence/gram_crossplate.csv)并隐藏浓度时，共同预测、起点直达、预测中态和实测中态的 RMSE 分别为 0.5264、0.6069、0.6076、0.6799。它只针对 23 个成对条件的双向核查。
- 冻结清除只关掉跨模式私有方向的交互，保留可见位移和速度。[状态更新](gram_state.py#L24)和[归零检查](gram_check.py#L64)明确了这个范围。它无法检验所有不可见历史。隐藏方向的范围也没有覆盖未建模偏差，不能解释为置信区间。

## 复核入口

在远程工作目录内用原运行环境执行。读表器是[历史程序](../../multistep-intervention/2026-12-10-ekar-branch/prepare.py)的同字节副本。工作目录内已有早期评分文件、冻结输出和处理表，不能在仅包含本地摘要的目录直接复分。

~~~sh
source env.sh
panel_dir="$D/lcw_branch_predictive_flow_20261211/ekar_source/panel"
"$P" -B placement_menu.py menu_source "$panel_dir/df_tx_MCF10A.xlsx"
"$P" -B placement_coverage.py menu_source "$panel_dir"
"$P" -B placement_evidence.py
sha256sum --check evidence/position_artifacts.sha256
~~~

固定半权重的两份重放在此前完成，分别在空白输出目录使用 half_replay.py 的 new clock 和 dev test transfer 两组参数，均开启 --compare-jk。完整输出在服务器，摘要目录只保留数值汇总、来源和摘要校验。复用已核验的历史封存输入，原始两份运行中部分相同的输入文件在逐字节验证后做过只读硬链接去重。因此再算的一致性验证了计算可复现，独立生物学验证仍需不同来源。
