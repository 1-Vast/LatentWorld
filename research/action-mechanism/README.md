# 动作机制与可辨识性

本主题回答三个相连的问题：在固定的程序坐标与冻结读出上，动作应当如何进入细胞群体的状态转移；从静态或早期观测学到的交互规则，冻结后能否在新起点、新环境与真实未来上复用；以及当多个机制都能解释同一批训练观测时，能否不唯一确定机制而给出同起点动作效用差的精确范围并据此选择动作。证据由已知真值的四维数值模拟与手算反例、sci-Plex3/A549 持续暴露评估、Cuomo/Jerber/Waddington-OT 严格未来留出与 Xenium 空间留出组成。边界：真实多步施加顺序与独立七臂因果实验尚未完成，真实数据部分多为群体均值或回顾排序，相关细胞系与测试分量此前已参与开发。

## 研究问题与实验设计

**动作进入隐空间的可证伪候选（2026-12-01-celcomen-mechanism）。** 研究把动作写成只在预先声明坐标上引入直接变化、再由各动作共享的状态转移传播的形式 \(T(z_t,u_t)=Fz_t+c+\sum_j u_{tj}m_j\odot(b_j+C_jz_t)\)，参考动作的即时增量固定为零，同一协议与间隔内共享 \(F,c\)。检验分三支。第一支是已知真值的有限样本模拟：四维数值状态、两个动作，训练于两种起点分布的 72 条含噪一步观测，在第三种起点分布用 128 个新起点开环推演，六个种子等权；同一批输入、误差与全程固定参数下比较局部加性（22 参数）、固定入口双线性（30 参数）、保持相同非零数的错位入口双线性（30 参数）与稠密双线性（60 参数），读出为第四步状态 RMSE，越低越好。第二支是历史 sci-Plex3 切片的回顾决策：264 个 24 小时处理井、36 个板内候选组、948 个组内对比（其中同剂量不同药 408 对），代价为 256 个基因相对同板同期对照的 RMS 位移，指标为首选后悔值（零最好）与排序一致率（越高越好）。第三支是逐动作参数化支撑诊断：44 个药物×浓度组合视为不同动作，单个接收坐标的 \(b_j+C_jz\) 在六个固定程序上共七个待估数，逐折计算训练秩与 264 个查询的行空间外成分。

**冻结交互能否生成新状态（2026-12-01-frozen-interactions）。** 研究检验静态观测拟合的细胞内、邻域交互矩阵冻结后，能否在新起点、新图与新空间环境下预测动态响应。第一支为四程序合成系统，六个种子，每种子 24 张静态训练图、3 张动态训练图与 12 张动态检验图，动作门与程序坐标固定，评价节点 RMSE 与矩阵逐元素 RMSE；并单独改变真实动态邻域作用幅度与符号，比较整套共享、静态冻结、仅动态拟合与只共享细胞内系数。第二支为 A549 实测：从两份重复的 1,550 与 2,223 个未处理对照细胞估计八个共同表达方向，覆盖四张晚期板、47 种药、188 个同药同浓度条件，训练时整药与整份晚期重复均留出，读出为固定 256 基因的 72 小时表达 RMSE，四板等权。第三支为 Cuomo 严格未来留出（62 训练、18 测试群体）与去重后 Jerber 两个方向（94 训练、3 测试或反之），逐群体计算基因 RMSE 后按独立连通分量等权。第四支为三张真实脑组织 Xenium 切片，每次训练两张、冻结到第三张，每切片 4,000 个参考细胞与 4,000 个中心细胞，遮蔽中心 52 个目标基因，比较本点与本点加真邻/度数匹配假邻/组成和度数匹配假邻（每中心 8 条边），RMSE 越低越好。

**机制未辨清时的动作选择（2026-12-01-supported-decisions）。** 研究把「哪些机制与训练观测相容」直接作为决策对象：给定动作-状态仿射动力学 \(z_{t+1}=(W_0+\sum_j u_{tj}W_j)[1;z_t]\)、训练行与固定读出，全部相容机制构成仿射族，同起点两组动作序列的两步效用差是同一组自由参数的二次多项式，在整个自由空间求精确上下界。设计含四部分：可手算的精确系统（9 个候选序列、36 对，训练观测仅两条且多个机制均能解释）；对保留原模型、只让两条训练输出各有独立有界误差 \(\pm\varepsilon\) 的敏感性分析，给出排序临界值；真实 A549 的 72 小时同剂量排序评估（188 个条件、两个方向、每板 94 个候选与 2,162 个同剂量配对）；Waddington-OT 两培养序列×两天严格未来检验（256 基因，另设 512 细胞等预算对照）。全部精确界结论由独立实现以分数运算复核。

## 关键结论与可比数值

以下数字均取自各实验包的 REPORT 或其证据 JSON；表头给出条件、留出单位与样本量，方向以箭头标注，不同表之间不得直接比较。

| 指标（方向） | 数据、留出单位与样本量 | 数值（原文有效位） | 证据 |
|---|---|---|---|
| 合成第 4 步状态 RMSE ↓ | 4 维状态、2 动作；72 条含噪一步观测、128 个新起点、6 种子等权 | 固定入口双线性 0.05697；局部加性 0.17251；错位入口 0.28175；稠密双线性 0.07245 | [simulation.json](2026-12-01-celcomen-mechanism/evidence/simulation.json) |
| 合成机制错位后状态 RMSE ↓ | 同上；训练与测试都遵循错位入口 / 仅测试环境换真入口 | 错位入口 0.05126（同表固定入口 0.18948）；仅测试换真入口时 0.33639–0.35613 | [simulation.json](2026-12-01-celcomen-mechanism/evidence/simulation.json) |
| 合成节点 RMSE ↓（已知矩阵） | 4 程序、6 种子；24 静态/3 动态训练图、12 张动态检验图 | 冻结静态 0.02301；仅动态拟合 0.17575；删除交互 0.61859；错配图 0.44079；邻域幅度 −0.5 时冻结 0.77656、反号 −1.0 时 1.03520（动态单训恒 0.17575） | [core/REPORT.md](2026-12-01-frozen-interactions/core/REPORT.md) · [results.json](2026-12-01-frozen-interactions/core/results.json) |
| 72 h 表达 RMSE ↓ | A549，47 药、188 个同药同浓度条件，四板宏均；留药且留晚期重复 | 静态八维投影 0.12236；统一标量收缩 0.12599；动态降秩岭 0.11635；零位移 0.12999；整条早期向量 0.16807 | [exposure/REPORT.md](2026-12-01-frozen-interactions/exposure/REPORT.md) · [e1.json](2026-12-01-frozen-interactions/exposure/e1.json) |
| 24 h 首选后悔值 ↓ | sci-Plex3 A549，264 个处理井、36 个板内候选组、948 个组内对比（408 个同剂量对） | 同细胞系同条件平均响应 0.00867；直接条件平均代价 0.00985；加性隐空间头 0.01508；加性 Ridge 0.01850；共享响应头 0.03022；剂量代价 0.02778；对照并列 0.04225 | [action-decision-replay.json](2026-12-01-celcomen-mechanism/evidence/action-decision-replay.json) |
| 24 h 排序一致率 ↑（全部配对 / 同剂量不同药） | 同上 | 直接条件代价 69.81% / 71.44%；同条件平均 68.62% / 69.40%；加性 Ridge 62.15% / 59.58%；加性隐空间 61.11% / 57.50%；共享响应头 57.57% / 58.13%；对照并列 50.00% / 50.00% | [action-decision-replay.json](2026-12-01-celcomen-mechanism/evidence/action-decision-replay.json) |
| 逐动作状态调制的可辨识性 | A549/K562/MCF7 三测试细胞系，44 个动作×6 程序×7 列 | 每折秩 2/7（单重复训练）、4/7（两重复）；两种预算各 0/264 个完整查询受支持；三折投影残差中位约 0.482、0.316、0.574 | [action-design.json](2026-12-01-celcomen-mechanism/evidence/action-design.json) |
| 两步动作效用严格排序 | 9 个候选序列、36 对、同一起点、共享仿射系数 | 联合求界 17/36 对有严格顺序；分别求界仅 12；16 对可在相容机制间翻转、3 对恒等；最小最大后悔唯一选择 (0,0)、最坏值 1/4 | [exact-results.json](2026-12-01-supported-decisions/decision/exact-results.json) · [review/REPORT.md](2026-12-01-supported-decisions/review/REPORT.md) |
| 排序临界观测误差 | 保留原模型，仅两条训练输出各有界误差 ±ε | 临界值 \((12\sqrt2-13)/17\approx0.23356\)（合成状态读出单位）；ε=1/4 时已存在反向选择 | [measurement-error.json](2026-12-01-supported-decisions/decision/measurement-error.json) |
| 72 h 同剂量排序一致率 ↑ | A549 已测 24 h 条件预测另一重复 72 h；四板等权，每板 94 候选、2,162 对 | 早期响应幅度 0.7061；静态输入方向加晚期映射 0.7164；动态降秩映射 0.7627；同剂量基线严格 0.5000 | [candidate-audit.json](2026-12-01-frozen-interactions/exposure/candidate-audit.json) · [second.json](2026-12-01-supported-decisions/exposure/second.json) |
| 严格未来群体 RMSE ↓（Cuomo/Jerber） | Cuomo 62 训练/18 测试群体；Jerber 3 训练/94 测试群体（留大分量） | Cuomo：持久性 0.34479；静态共用 0.33989；强收缩底座 0.33652；强底座再加静态交互 0.34885。Jerber：持久性 0.22534 对静态条件修正 13.47217 | [future/REPORT.md](2026-12-01-frozen-interactions/future/REPORT.md) |
| 严格未来群体 RMSE ↓（Waddington-OT） | Dox 两序列；仅 C1 Day 0–6 选基因并拟合；C1/C2 的 Day 6→6.5 与 Day 6→7；256 基因 | C1 D6.5：沿用 0.38425、RNA 直接 0.26823、仅时间 0.28571；C2 D6.5：0.37515 / 0.19976 / 0.22360；C1 D7：0.27200 / 0.22319 / 0.18988；C2 D7：0.33147 / 0.20696 / 0.17419 | [future/REPORT.md](2026-12-01-supported-decisions/future/REPORT.md) |
| 空间遮蔽重建 RMSE ↓ | 3 张 Xenium 脑切片、逐切片留出、每切片 4,000 中心、52 个遮蔽目标基因 | S2 本点+深度 0.91168；本点+真邻 0.92143；单拷贝/纯零列公平审计 0.911475 | [spatial/REPORT.md](2026-12-01-frozen-interactions/spatial/REPORT.md) · [S2-local-audit.json](2026-12-01-frozen-interactions/spatial/S2-local-audit.json) |

## 对照、负结果与更正

1. **静态整套规则可直接冻结为动态规则的假设被推翻。** 原说法：静态观测学到的细胞内与邻域交互矩阵冻结后即可在新起点、新图上生成动态响应（合成共享真值下设此结论成立，节点 RMSE 0.02301）。依据：把真实动态邻域作用减半后冻结误差升至 0.25980、反号后 1.03520，均落后于动态单训的 0.17575；错配图的冻结误差 0.44079（[core/REPORT.md](2026-12-01-frozen-interactions/core/REPORT.md) 第 33–39 行）。当前说法：只保留「静态方向用于状态编码、传播系数由真实时间或干预数据单独估计」；细胞内与邻域共享约束须分别接受跨环境留出检验，无条件共享整套静态参数已有明确反例（[frozen-interactions/REPORT.md](2026-12-01-frozen-interactions/REPORT.md) 第 3、9、52 行）。
2. **Jerber 严格未来外推失败，作为负结果保留。** 原说法：静态交互修正可迁移到严格未来群体。依据：Jerber 留出大分量时静态条件修正 RMSE 达 13.47217，沿用当前表达为 0.22534；该方向只有三个训练群体（[future/REPORT.md](2026-12-01-frozen-interactions/future/REPORT.md) 第 11 行；[frozen-interactions/REPORT.md](2026-12-01-frozen-interactions/REPORT.md) 第 29 行）。当前说法：该折不删、不并入均值，明确记为外推失败；Jerber 只有历史间隔，留出大分量时训练侧接近零。
3. **强底座上静态项反而变差。** 原说法：静态交互改善 Cuomo 逐基因预测（对角基线 0.34159 → 静态共用 0.33989）。依据：先扣除每个基因自身收缩能解释的方向后，静态项把强底座 0.33652 抬到 0.34885；F3 观测到的净 MSE 收益仅 \(4.99\times10^{-5}\)，且在 Jerber 两个方向均由持久性胜出（[future/REPORT.md](2026-12-01-frozen-interactions/future/REPORT.md) 第 9、14–15 行）。当前说法：静态交互只作为「依赖所用底座」的条件候选，严格未来主比较仍用简单强基线。
4. **空间邻域没有可检测增量，且被有效正则差异解释。** 原说法：真实邻域比保度数/组成的假图更有信息，因此邻域分支可进入核心动态模型。依据：真图确实优于组成匹配假图，但在三张切片均差于本点；控制可见测序深度并修正「重复本点特征改变 Ridge 有效惩罚」后，单份本点输入 0.91148、真邻 0.92143，宏平均相对本点上升约 1.07%，Alzheimers 上度匹配假图甚至略优于真图（[spatial/REPORT.md](2026-12-01-frozen-interactions/spatial/REPORT.md) 第 27、42、50 行；[S2-local-audit.md](2026-12-01-frozen-interactions/spatial/S2-local-audit.md)）。当前说法：S1 的「局部对应影响重建」收窄为「此信息设定下有局部关联」，不支持把空间邻域模块合入核心。
5. **旧神经头在真实决策回放中落后于简单条件平均。** 原说法：既有共享响应头可用于在同一背景中选择动作。依据：24 小时回放中共享响应头首选后悔 0.03022，加性隐空间头 0.01508，而同细胞系同条件平均响应 0.00867、直接条件平均代价 0.00985 更优；三个留出细胞系、两个重复方向一致。同剂量配对下加性隐空间头与共享头的顺序略有逆转，但两者仍落后于同条件平均（[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 60–71 行；[action-decision-replay.json](2026-12-01-celcomen-mechanism/evidence/action-decision-replay.json)）。当前说法：该回放只评价旧模型在这批候选上的回顾决策能力，真实多步表现仍待测；真实「同起点」仅近似为同一参考背景。
6. **收缩外推的改善低于预设门槛。** 原说法：早期响应幅度可沿用到晚期表达。依据：零位移 RMSE 0.12999，用两份早期重复估计收缩系数后 0.12698，平均改善 2.32%，四板中只有 plate49 改善，低于本轮预设的 5% 真实泛化参照；以 1/2 乘早期向量为 0.13143（[supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 55 行；[second.json](2026-12-01-supported-decisions/exposure/second.json)）。当前说法：只支持 A549 延续暴露、群体均值与该面板上的回顾排序，不能外推为新起点选择。
7. **排序收益不等于表达恢复。** 原说法：早期幅度含有可用于 72 小时预测的信息。依据：同剂量排序一致率 0.7061 高于 0.5，但整条早期向量沿用到 72 小时的 RMSE 0.16807 差于预测零位移 0.12999（[frozen-interactions/REPORT.md](2026-12-01-frozen-interactions/REPORT.md) 第 23 行；[exposure/REPORT.md](2026-12-01-frozen-interactions/exposure/REPORT.md) 第 19 行；[supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 53 行）。当前说法：排序质量与表达向量恢复必须分开报告；二者由不同指标支持。
8. **逐动作状态调制在该切片上不可辨识。** 原说法：逐条件 7 个参数（\(b_j+C_jz\) 在六个程序上）可从该数据识别，从而解释每个动作的调制。依据：每折秩仅 2/7，两重复也仅 4/7；两种训练预算各 0/264 个完整查询受支持；全部重复下三折投影残差中位约 0.482、0.316、0.574（[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 75 行；[action-design.json](2026-12-01-celcomen-mechanism/evidence/action-design.json)）。当前说法：该切片只支持共享低维描述符或加性响应；逐动作线性解释需同一动作在更多独立起点上变化。
9. **精确证书的两类反例与更正。** 原说法：两条训练观测即可恢复动作-状态交互，候选序列的效用顺序可由点估计直接给出。依据：允许未知自然截距后主比较在整条实轴上变化；独立审阅发现两处会颠倒结论的浮点案例——病态矩阵把可行负值算成约 +0.15、大数相减把精确值 −1 算成 +4，后者从训练行全程精确计算返回 −1（[supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 33、39 行；[review/REPORT.md](2026-12-01-supported-decisions/review/REPORT.md) 第 58–61 行）。当前说法：显示为数学证书的结果一律走精确有理数入口；该入口要求有理数训练行、线性仿射动力学、固定读出与两步，非线性状态特征、反馈策略、二次效用需新的求界方法。
10. **历史记忆的证据受等细胞预算限制（跨实验包对照）。** 原说法：加入匹配历史或先验速率核可提升 Cuomo 已知阶段预测（平均位移 0.25145 → 仅当期核岭 0.24493 → 加匹配历史 0.24187）。依据：在等 512 细胞预算下，池化两份当期样本为 0.27676，优于「一份历史+一份当期」0.29517；历史错配与等细胞预算使记忆解释受限（[supported-decisions/future/REPORT.md](2026-12-01-supported-decisions/future/REPORT.md) 第 12 行；[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 13 行；[supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 61 行）。当前说法：记忆类结论只能在与同预算对照同时报告时主张，且不能转为「编码器保留该起点特有未来信息」。
11. **数字冲突：同一 R6 标量收缩基线出现两个末位值。** 原说法→依据→当前说法：同一「R6 标量收缩、Cuomo 严格留出」基线，[framework-audit.md](2026-12-01-celcomen-mechanism/evidence/framework-audit.md) 第 25 行写作 **0.33653**（引 R6 原值），而 [frozen-interactions/future/REPORT.md](2026-12-01-frozen-interactions/future/REPORT.md) 第 9 行与 [supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 61 行写作 **0.33652**。两处出处均保留、不合并取舍；疑为同一量在不同复算或舍入下的末位差，尚需以原始回执判定。
12. **数字口径差异：两个「早期向量×统一收缩」结果不可互换。** frozen-interactions 用留药训练标签校准的统一标量得 0.12599（[exposure/REPORT.md](2026-12-01-frozen-interactions/exposure/REPORT.md) 第 15 行）；supported-decisions 用两份早期重复估计交叉收缩系数得 0.12698（[second.json](2026-12-01-supported-decisions/exposure/second.json)）。两者校准数据、折叠与目标集合不同，数值接近但不相同；本报告未把它们合并为同一基线。

## 限制与未决

- **真实多步顺序未验证。** 本主题的核心主张是「冻结规则可跨起点复用」，但决定性的独立留出数据——具有处理前样本、实测施加顺序与独立局部读出的群体实验——尚未完成；候选双线性头的真实多步表现仍待测。建议的 5% 改善尺度只是下一批数据解盲前的暂定实用标准（[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 97、123 行）。
- **真实数据的开发暴露。** 三个 A549 测试细胞系此前已用于方法开发；参考是同期对照且多个处理井共享它；真实「同起点」只近似为同一参考背景；72 小时结论条件于 188 个成功观测的药物与剂量组合（[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 71 行；[core/REPORT.md](2026-12-01-frozen-interactions/core/REPORT.md) 第 57 行；[exposure/REPORT.md](2026-12-01-frozen-interactions/exposure/REPORT.md) 第 9 行）。
- **严格未来与空间留出的独立性有限。** Cuomo、Jerber 的测试分量此前都参与过项目开发；Jerber 去除共享 HipSci 供体后仅两个方向，其中一向只有三个训练群体；三张 Xenium 切片的供体、病理与切片身份完全共线，假图未匹配边长，且没有空间未来或干预时钟（[frozen-interactions/REPORT.md](2026-12-01-frozen-interactions/REPORT.md) 第 29–31 行；[spatial/REPORT.md](2026-12-01-frozen-interactions/spatial/REPORT.md) 第 46–52 行）。
- **合成实验的覆盖范围。** 模拟只比较固定最小二乘与一个等密度错位入口，未在真实资料上端到端重训整个神经网络；真实评测仍需训练内正则化、多个匹配随机入口与软门（[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 45–54、77 行）。
- **精确决策结论的适用条件。** 结论限于两步、给定控制仿射族、固定线性读出与有理数入口；三步以上、非线性状态特征、状态依赖反馈策略、二次终点效用与任意观测误差都需新的求界方法；有限样本下的排序临界值只有合成读出单位，不能换算为真实 RNA 测量噪声（[supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 33、39 行；[review/REPORT.md](2026-12-01-supported-decisions/review/REPORT.md) 第 5 行）。
- **验收未完成项。** 独立受支持方向上的「正确入口优于匹配随机入口」、冻结参数交换的可迁移性、独立实测顺序交互的方向与量级复现均未完成；对 LatentCellWorld 核心的合并建议仍为**暂缓**（[celcomen-mechanism/REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) 第 97、123 行；[supported-decisions/REPORT.md](2026-12-01-supported-decisions/REPORT.md) 第 78–86 行）。

## 事实覆盖表

| 关键事实 | 本报告位置 | 原始依据（相对路径） |
|---|---|---|
| 固定入口双线性在合成第 4 步 RMSE 为 0.05697，错位入口为 0.28175 | 关键结论表第 1 行 | `2026-12-01-celcomen-mechanism/evidence/simulation.json` |
| 动态邻域作用减半/反号使冻结静态矩阵误差升至 0.25980/1.03520 | 对照第 1 条 | `2026-12-01-frozen-interactions/core/REPORT.md` |
| A549 72 h 四板宏均：静态投影 0.12236、统一标量 0.12599、动态降秩 0.11635 | 关键结论表第 4 行 | `2026-12-01-frozen-interactions/exposure/REPORT.md` |
| 24 h 决策回放八臂的首选后悔与排序一致率 | 关键结论表第 5–6 行 | `2026-12-01-celcomen-mechanism/evidence/action-decision-replay.json` |
| 两步效用联合求界 17/36 严格、最小最大后悔 1/4 | 关键结论表第 8 行 | `2026-12-01-supported-decisions/decision/exact-results.json` |
| 同一 R6 标量收缩基线的 0.33653 与 0.33652 末位冲突 | 对照第 11 条 | `2026-12-01-celcomen-mechanism/evidence/framework-audit.md` |
| 逐动作状态调制秩 2/7、4/7 与 0/264 受支持查询 | 关键结论表第 7 行 | `2026-12-01-celcomen-mechanism/evidence/action-design.json` |

## 复核入口

以下链接均相对本报告所在目录，均为现行实验包内的报告、协议与结果文件。

**主题一实验包 1：动作机制（2026-12-01-celcomen-mechanism）**
- [REPORT.md](2026-12-01-celcomen-mechanism/REPORT.md) · [PROTOCOL.md](2026-12-01-celcomen-mechanism/PROTOCOL.md)
- 证据：[simulation.json](2026-12-01-celcomen-mechanism/evidence/simulation.json) · [action-decision-replay.json](2026-12-01-celcomen-mechanism/evidence/action-decision-replay.json) · [action-design.json](2026-12-01-celcomen-mechanism/evidence/action-design.json) · [remote-replay.json](2026-12-01-celcomen-mechanism/evidence/remote-replay.json) · [framework-audit.md](2026-12-01-celcomen-mechanism/evidence/framework-audit.md)
- 代码：[simulate.py](2026-12-01-celcomen-mechanism/simulate.py) · [local_transition.py](2026-12-01-celcomen-mechanism/local_transition.py) · [action_design.py](2026-12-01-celcomen-mechanism/code/action_design.py) · [action_decision_replay.py](2026-12-01-celcomen-mechanism/code/action_decision_replay.py)

**主题一实验包 2：冻结交互（2026-12-01-frozen-interactions）**
- [REPORT.md](2026-12-01-frozen-interactions/REPORT.md) · [PROTOCOL.md](2026-12-01-frozen-interactions/PROTOCOL.md)
- 核心：[core/REPORT.md](2026-12-01-frozen-interactions/core/REPORT.md) · [core/PROTOCOL.md](2026-12-01-frozen-interactions/core/PROTOCOL.md) · [core/results.json](2026-12-01-frozen-interactions/core/results.json) · [core/e1-independent.json](2026-12-01-frozen-interactions/core/e1-independent.json)
- 实物：[exposure/REPORT.md](2026-12-01-frozen-interactions/exposure/REPORT.md) · [exposure/PROTOCOL.md](2026-12-01-frozen-interactions/exposure/PROTOCOL.md) · [exposure/e1.json](2026-12-01-frozen-interactions/exposure/e1.json) · [exposure/e2.json](2026-12-01-frozen-interactions/exposure/e2.json) · [exposure/e3.json](2026-12-01-frozen-interactions/exposure/e3.json) · [exposure/candidate-audit.json](2026-12-01-frozen-interactions/exposure/candidate-audit.json)
- 未来与空间：[future/REPORT.md](2026-12-01-frozen-interactions/future/REPORT.md) · [future/F1.json](2026-12-01-frozen-interactions/future/F1.json) · [future/F2.json](2026-12-01-frozen-interactions/future/F2.json) · [future/F3.json](2026-12-01-frozen-interactions/future/F3.json) · [spatial/REPORT.md](2026-12-01-frozen-interactions/spatial/REPORT.md) · [spatial/S1.json](2026-12-01-frozen-interactions/spatial/S1.json) · [spatial/S2.json](2026-12-01-frozen-interactions/spatial/S2.json)

**主题一实验包 3：支持的决策（2026-12-01-supported-decisions）**
- [REPORT.md](2026-12-01-supported-decisions/REPORT.md) · [PROTOCOL.md](2026-12-01-supported-decisions/PROTOCOL.md) · [ITERATIONS.md](2026-12-01-supported-decisions/ITERATIONS.md)
- 精确决策：[decision/exact-results.json](2026-12-01-supported-decisions/decision/exact-results.json) · [decision/selection.json](2026-12-01-supported-decisions/decision/selection.json) · [decision/measurement-error.json](2026-12-01-supported-decisions/decision/measurement-error.json)
- 实测与复核：[exposure/first.json](2026-12-01-supported-decisions/exposure/first.json) · [exposure/second.json](2026-12-01-supported-decisions/exposure/second.json) · [future/REPORT.md](2026-12-01-supported-decisions/future/REPORT.md) · [review/REPORT.md](2026-12-01-supported-decisions/review/REPORT.md) · [review/identified_replay.json](2026-12-01-supported-decisions/review/identified_replay.json)

## 实验包清单

| 实验包 | 回答的问题 | 入口 |
|---|---|---|
| `2026-12-01-celcomen-mechanism` | 能否学到可跨起点复用的动作机制 | [REPORT](2026-12-01-celcomen-mechanism/REPORT.md) |
| `2026-12-01-frozen-interactions` | 冻结交互规则后能否生成新的生物状态 | [REPORT](2026-12-01-frozen-interactions/REPORT.md) |
| `2026-12-01-supported-decisions` | 用尚未辨清的机制能否选择动作 | [REPORT](2026-12-01-supported-decisions/REPORT.md) |
