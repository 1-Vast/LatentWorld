# 非配对终点 summary 档案

本轮没有原 H5AD 与原 v5 代码，导出器采用显式回调，不猜测原包 API。每个外层划分单独导出一份 NPZ 与 JSON；两个文件均为实际本地文件，NPZ 禁止 pickle。

## NPZ 数组

J 是实验群体记录数，K 是固定状态坐标数，A 是 action 特征数，G 是共同实测 RNA 基因数。

| 数组 | 形状 | 来源 |
|---|---|---|
| source_mean | J × K | 当前记录的源群体 |
| source_covariance | J × K × K | 源群体加权总体协方差；不来自目标 |
| target_mean | J × K | 同条件独立目标群体；仅训练标签/评分 |
| action / reference_action | J × A | 固定外部特征，同版本同顺序 |
| source_rna_mean / target_rna_mean | J × G | 相同实测 RNA 面板与预处理；本 runner 要求非负 log1p 量 |
| contexts，可选 | J × C | 预测时已知的背景；未来终点不得进入 |
| spatial_cross，可选 | J × K × K | 真实源图上的 cross-moment，必须提供观测图 provenance |

summary runner 预测群体均值；不能据这些摘要单独评估细胞分布。完整样本分布需通过核心 evaluate_populations 或 distribution-demo 所示接口另行评分。

## Manifest

完整可运行示例在 results/archive_input/smoke.json，明确标记 synthetic。实际数据必须替换所有来源和摘要，禁止把示例 hash 当真实证据。

必需字段：

- schema = lcw.unpaired.summary.v1。
- reference_semantics = contemporaneous_control 或 observational_stage。前者不学习虚假的自然时间漂移；后者只是协议阶段预测，不是已识别干预。pretreatment 自然漂移需要额外对照，本 runner 不支持。
- coordinate_id、coordinate_features、action_schema_id。
- training_transform_sha256：实际训练变换/编码器的摘要。
- feature_mask_sha256：共同测量 mask 的摘要。缺失或隐藏不能等同于实测零。
- program_or_feature_provenance：真实程序来源/版本，或者明确的非生物计算坐标。
- expression_genes：同顺序共同实测基因。
- npz_sha256：由 write_archive 从实际字节生成。
- indivisible_relations：至少包含 unit_id，以及 source_sample_id / target_sample_id / control_id 的共用物理身份组；按实际依赖加入 donor_id、pool_id、section_id 等。
- records：每行至少 unit_id、source_sample_id、target_sample_id、control_id、action_id、split。

unit_id 必须是所声明不可分关系的独立连通分量，不是将同培养池的不同 donor 伪装成独立单元。若一个连通分量包含不同 unit_id，loader 会拒绝。可额外保存 donor_id/aggregation_id 描述供体，但本 runner 以独立 unit 宏平均；这一口径不能与历史 donor 加权分数直接混算。

action_id 应标识实验 action；剂量/靶点/化学描述完整保存在固定 feature 中。seen-condition 平均位移只在 action_id 与 action contrast 同时匹配时可用。未见条件记 unavailable，不采用全局均值隐式回退。全局均值臂明确标为 weak，不能作为跨 action 机制成功的依据。

## 从已有编码器导出

export_unpaired_population_summaries 接受源群体列表、目标群体列表和冻结 encode 回调。每个列表位置表示同实验条件的两个人群，源/目标细胞数可不同，不作行配对。

1. 在外层训练折内确定共同实测面板、HVG、归一化统计、程序定义、尺度和读出超参数候选。
2. 完整文库计数归一化在选输出基因前完成。不要对原始 counts、log2 表达和 log1p(CP10k) 不加区分地调用同一变换。
3. 复核 source/target/vehicle 的真实参考含义，建立所有物理样本关系。
4. 令 encode 在 eval/frozen 状态产生同坐标输出。若经 NumPy 接口从 GPU 导出，由原适配层负责 detach、device 和 dtype。
5. 生成源矩、训练/评分用目标矩，写入实际 manifest，调用 write_archive。
6. 运行 archive CLI。验证集选择各臂超参数；测试目标只能用于评分或明确命名的 oracle。

## 数据隔离与权重

文件哈希只能绑定所提交的文件，不能证明文件内容真实或变换真的未看过测试。上游预处理日志、原始身份表和训练 manifest 必须一并保留。

Ridge 与 KRR 使用显式单位权重、训练加权尺度。复制同一记录并按比例拆分权重不会改变所代表的加权目标。分布采样种子与训练种子均不计入独立 unit 数。

本轮已经运行“改变测试 target_mean / target_rna_mean，普通预测与验证选择完全不变”的破坏测试；只有显式 oracle 预测会随真实目标改变。此性质检查不替代真实数据上游审计。
