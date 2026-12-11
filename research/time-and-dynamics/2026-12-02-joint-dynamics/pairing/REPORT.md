# 群体身份配对与非配对静态表示

2026-12-02。真实Cuomo固定预算预检中，保留群体身份配对优于移除或部分移除，说明阶段边际之外的对应关系有预测信息。仅在相同训练RNA上拟合的静态PCA8维却明显较差。现已从官方固定Census版本取得真实source h5ad并实算，新增解离单细胞与Visium分开记录，见后续追加。

## 固定任务与配对含义

以下旧实验回执的 `dataset_id` 字段记录固定 Census 发布版 H5AD 的文件 UUID。对应的 Discover 数据集 UUID 由公开索引的 `dataset_deployments` 与 `explorer_url` 核对，五份源数据的两类标识、集合 ID 和固定下载地址均另列。[来源对应表](source-identities.json)

输入为已有发布Cuomo panel，59训练donor–experiment群体，18测试群体，测试expt_43/44/45各6群体。每群体每阶段16个独立细胞、同16实测基因、day0/1/2。目标为day2全群体均值，保持同一真实未来和相同训练测试划分。此前独立核验训练测试donor、experiment、plate、sample、cell ID无交集。本轮不是新增确认数据。

群体配对指同donor–experiment在相邻阶段的样本身份。它没有提供同一细胞的前后表达。移除配对时，对未保留训练群体无放回循环置换，全部各阶段训练边际与数量严格不变。五种子只重复错配方式，不能当独立生物重复。相同置换用于两个相邻区间。

共享仿射转移含阶段截距与岭系数，λ1，训练真实day0→day1、day1→day2，冻结后两步开环或用实测day1重启。原16维RNA与PCA8维分别拟合自己的转移，PCA解码为静态逆投影。本协议在计算前写入PROTOCOL.md。

## 本地真实计算

先对每个测试组件计算RMSE，再对组件与五错配种子等权。

| 表示 | 保留配对比例 | 两步开环RMSE | 实测day1重启RMSE |
|---|---:|---:|---:|
| 原16维RNA | 100% | **0.218279** | **0.227552** |
| 原16维RNA | 50% | 0.223337 | 0.242327 |
| 原16维RNA | 25% | 0.233684 | 0.256116 |
| 原16维RNA | 0% | 0.230865 | 0.258396 |
| 同域静态PCA8 | 100% | 0.309449 | 0.311890 |
| 同域静态PCA8 | 50% | 0.315257 | 0.314262 |
| 同域静态PCA8 | 25% | 0.317551 | 0.321108 |
| 同域静态PCA8 | 0% | 0.318318 | 0.324921 |

0%配对模型仍使用阶段边际及有正则的偶然关联，其开环误差未必等于阶段均值。25%与0%非单调表明有限错配和估计噪声，不能由这几个比例推出监督量幂律。100%条件五seed实际相同，不增加训练随机性。

PCA为在训练day0/day1共1888个静态细胞上拟合，只有方差目标。它损失了部分基因方向，且静态线性逆投影存在读出瓶颈，不能把其劣势全归因于非配对预训练的原则。当前结果反驳该具体PCA8压缩在本读出上的增益。一般静态深度预训练、多模态或不同rank尚未经本轮验证。

实测重启也没有自动超越开环。阶段收缩、不同区间估计与真实中间样本噪声均可能影响误差，需要按逐单位结果检验。当前表无法确定具体原因。

## Census初始登记接口与实际偏离

`datatset/CELLxGENE Census/data.txt` 仅为Discover网址，没有矩阵、版本或细胞身份。因此本轮没有将其他本地静态数据冒充Census。Census官方使用SOMA组织版本化的静态细胞RNA，并提供 `open_soma` 与 `get_anndata` 查询。Census中的跨样本来源不建立纵向细胞身份，也不能生成本任务缺失的时间配对。[官方Census文档](https://chanzuckerberg.github.io/cellxgene-census/)

初始登记的fetch_census.py固定官方LTS `2025-11-08`，使用human lung、is_primary_data，限定joinid<=500000后最多1888细胞，读取相同16Ensembl与raw_sum。归一化为log1pCP10k，保留dataset、donor、assay、tissue和joinid。数据集记录若含Cuomo/Jerber标题则报错。只做标题排除无法完整排除所有来源重叠，最终需对具体dataset文献和细胞身份核验。

Census肺组织与发育干细胞存在组织域差异，Cuomo已有归一化表达与Census raw_sum CP10k也有口径差异。因此即使取得切片，外域静态先验的收益或退化需要同时考虑域和测量尺度。静态预训练只能约束表示，转移仍由真实Cuomo群体标签学习。

## 复算与归档

```bash
python pairing/run.py
```

从研究根目录执行，使用 NumPy 和归档的 Visium 切片 `census.npz`。`results.json` 逐组件列出误差，`predictions.npz` 保存全部逐测试群体表达及面板行号。原登记的 SOMA 接口 `python pairing/fetch_census.py` 需要官方 cellxgene-census 环境与网络，输出独立的 `lung-soma` 文件。

本地第一阶段与随后官方 source 文件计算均已完成。上述待获取说明是初始接口记录，后续实际恢复路线与结果见以下追加。复核读出是发育群体表达。


## 实际获取与追加分解

Windows Python3.11环境已创建，cellxgene-census因TileDB源码编译缺NMake失败。改用官方release.json固定2025-11-08 LTS及其匿名S3 h5ads源文件成功获取，全部dataset UUID与uns citation可追溯。

先取得的主域外附加文件为human正常乳腺Visium GSM6592057_M10，dataset 60d5175f-f477-48b2-8396-ad76be2c3310，原4992 spots×35477 genes，选1888 primary spots，X为整型原始计数，全35477基因和归一化log1pCP10k。原文10.1016/j.labinv.2023.100258，与Cuomo/Jerber不同来源。该文件确为Census官方source，但spot不能称单细胞。PCA8完整配对开环0.789762，实测重启0.788782，受域中心和固定解码限制。

随后分析两份human解离单细胞source h5ad。肝B细胞dataset0895c838-e550-48a3-a777-dbcd35d30272，146细胞，原文10.1002/hep4.1854；扁桃体非淋巴dataset00ff600e-6e2e-4d76-846f-0eec4f0ae417，363细胞，原文10.1126/sciimmunol.abe6291。两文件is_primary_data全部False，为官方source中的secondary视图，不能互称Census主矩阵。本比较保留这一限制。两者使用raw/X整型原始计数及全raw基因和，不把已归一化X重新当counts。

扁桃体缺原16基因中的SEMA3F与CFTR，所以所有同域和外域分支统一14个实测Ensembl坐标，缺失未补零。静态预算均146，固定seed832无放回。仅迁主轴的校准版本用训练Cuomo静态中心，并在解码后补回训练day2完整均值的PCA正交分量，未读取测试标签。

| 146静态样本、14基因 | 原域中心开环 | Cuomo训练校准开环 | 校准实测重启 |
|---|---:|---:|---:|
| 同域Cuomo | 0.241189 | 0.228100 | 0.227015 |
| 肝B secondary source | 1.525132 | 0.221557 | 0.219701 |
| 扁桃体secondary source | 1.304995 | 0.217090 | 0.227912 |

中心与正交均值的校准显著改变结论，外域原中心惩罚不能全归于轴本身。两份secondary source作为补充比较，主比较现使用下述primary肝脏解离单细胞。当前固定PCA结果尚不支持普遍静态预训练收益。文件singlecell-results.json保留来源、primary数、逐单位误差，singlecell-predictions.npz保留预测。执行python pairing/singlecell.py，完整重建需三个对应source h5ad、run.py及Cuomo panel；紧凑离线入口见下文。

原0%配对是伪配对，现另加纯阶段边际版：0%斜率固定零，阶段均值只用所有训练边际；25/50/100%仅用真实对应的子集拟合中心化共享斜率，余下不造配对。RNA两步RMSE分别0.232144、0.230022、0.222023、0.218493。此对照更直接限定真实身份带来的增量。


## Primary解离单细胞主比较与登记偏离

实际主来源为healthy donor liver cholangiocytes，dataset `0c9a8cfb-6649-4d52-b418-6d8e56bd7afe`，原文DOI `10.1016/j.jhep.2023.12.023`。官方固定LTS source文件含1011细胞，其中832个is_primary_data=True，均以raw/X原始计数和全32596基因总和计算log1pCP10k。仅从这832个primary细胞抽取146个用于静态PCA。该研究与Cuomo/Jerber为不同文献来源，记录24个C开头肝供体类别。解离测序assay为10x 3' v2及10x 5' v1。Visium保留为spot补充比较，两个secondary单细胞视图也仅作补充。

相对最初肺组织、1888细胞、16基因登记，此处实际改为肝胆管细胞、146细胞、14共同基因。原因是Windows SOMA依赖安装失败后转向官方h5ad恢复，且三份可读取解离来源的共同基因和最小预算受扁桃体与肝B细胞文件限制。该修改发生于本轮探索中，原登记保存在PROTOCOL.md，fetch_census.py保留肺组织原方案入口。本结果属于偏离登记后的探索，不能作为原肺组织协议的完成结果。

| 146静态样本、14基因 | 原域中心开环 | Cuomo训练校准开环 | 校准实测重启 |
|---|---:|---:|---:|
| 同域Cuomo | 0.241189 | 0.228100 | 0.227015 |
| primary肝胆管单细胞 | 0.913020 | 0.221966 | 0.227985 |

校准静态轴时仍用真实Cuomo群体阶段配对学习转移。测试目标未参与中心、主轴、转移或正交均值拟合。该比较衡量静态轴在固定读出和任务上的迁移，不能解释为静态数据学习到了时间机制。

## 结果后探索的随机轴与完整坐标对照

`axis_controls.py`在相同14基因、训练中心和训练day2正交均值校准下，比较primary PCA8轴与seed 0至99生成的固定随机正交八维轴。随机轴不读取表达，100个seed仅刻画压缩方向敏感性，不能作为生物重复或用来挑选最终模型。完整14维仿射Ridge使用同一群体配对、阶段指示和lambda1。

| 对照 | 两步开环RMSE | 实测day1重启RMSE |
|---|---:|---:|
| primary PCA8 | 0.221966 | 0.227985 |
| 随机正交8维，100轴组均值 | 0.222578 | 0.227047 |
| 随机轴组标准差 | 0.004285 | 0.005558 |
| 完整14维 | 0.216862 | 0.228554 |

开环有41/100随机轴组误差不高于primary，重启有57/100。primary相对随机均值开环降低0.000612，重启增加0.000937。相对完整14维，primary开环增加0.005105，重启降低0.000569。当前结果未显示primary静态轴有稳定的特异优势。所有差值为探索描述，未作显著性推断。

## 紧凑离线复算

保留原目录相对层级。上传pairing中的`singlecell.py`、`run.py`、`axis_controls.py`、`singlecell-inputs.npz`、`singlecell-source-receipts.json`，并提供原有`research/2026-12-01-predictive-state/panel.npz`与`panel.json`。运行环境仅需NumPy，离线入口不加载h5py。

```bash
python pairing/singlecell.py --offline
python pairing/axis_controls.py
```

输入缓存保存三份来源经全 raw 基因总和归一化后的全部有效细胞及共同基因。[来源回执](singlecell-source-receipts.json) 保存原 H5AD SHA-256、数据集 UUID、primary 数量和论文。若从源文件重建，以下命令从研究目录运行，将三个版本化的公开对象下载到 `pairing/`。安装 `h5py`、SciPy 和 NumPy 后运行 `python pairing/singlecell.py`。恢复 Visium 可用同一地址模板和 [Visium 回执](census-receipt.json) 的 UUID，然后运行 `python pairing/prepare_census_source.py`。

```powershell
$sources = Get-Content -Raw pairing/singlecell-source-receipts.json | ConvertFrom-Json
foreach ($source in $sources) {
    $id = $source.dataset_id
    $target = "pairing/$id.h5ad"
    Invoke-WebRequest "https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2025-11-08/h5ads/$id.h5ad" -OutFile $target
    if ((Get-FileHash -LiteralPath $target).Hash -ne $source.sha256) { throw "Source digest mismatch for $id" }
}
```

新服务器从三份解离数据的 H5AD 重放，随后从紧凑切片重放随机轴。群体线性对照、解离数据和随机轴的本地／服务器预测最大逐元素差分别为 `6.22e-15`、`2.77e-7`、`1.34e-15`。从研究目录运行 `python -B pairing/verify.py` 可用原始 Cuomo 留出群体和归档预测独立复算三项实验全部逐组 RMSE。[跨平台对照回执](server-replay.json)


## 独立肺来源恢复核查

随后用 Discover 元数据中的部署 UUID 关联固定 LTS 的 S3 对象列表，取得 47.47 MB 的人肺文件。source UUID `6e00ccf7-0749-46ef-a999-dba785630d52`，Discover dataset `abc9f4b8-a573-4aab-990a-fe943c7d83d7`，题为 Single cell transcriptomic profiling identifies molecular phenotypes of newborn human lung cells，DOI `10.3390/genes15030298`。它含5499个人肺解离细胞，全部is_primary_data=True，供体D038与D051，10x 3' v2，raw/X整数计数且覆盖全部16基因。该不同文献来源未使用Cuomo/Jerber数据。

此次单独恢复肺组织、1888静态细胞预算、16基因条件，seed832抽样、全raw基因和归一化log1pCP10k、PCA8。仍保留Cuomo原训练测试划分和群体身份配对。与最初登记仍有差异，来源为官方LTS source h5ad而非SOMA joinid限定切片，且使用后追加的训练中心与day2正交均值校准。此为结果后恢复验证，不能改写原登记或取消之前的偏离记录。

| 1888静态样本、16基因、训练校准 | 两步开环RMSE | 实测day1重启RMSE |
|---|---:|---:|
| primary肺PCA8 | 0.228543 | 0.235061 |
| 同预算Cuomo PCA8 | 0.221921 | 0.225488 |
| 完整RNA16 | 0.218279 | 0.227552 |
| 随机正交8维，100轴组均值 | 0.227007 | 0.230387 |
| 随机轴组标准差 | 0.005534 | 0.006432 |

100组随机轴中61组开环、78组重启误差不高于肺PCA8。肺轴相对同预算Cuomo开环增加0.006623、重启增加0.009573，相对完整RNA分别增加0.010265与0.007509。此来源的静态主轴未显示增益，与肝来源小预算探索的边界一致。

独立文件`lung_validate.py`、`lung-inputs.npz`、`lung-source-receipt.json`、`lung-results.json`和`lung-predictions.npz`保留完整重建。上传脚本、输入NPZ和receipt，复用run.py与原Cuomo panel，在研究根目录运行`python pairing/lung_validate.py`即可仅用NumPy重放。首次没有缓存时会从本地`lung-source.h5ad`提取，需要h5py和SciPy。缓存重放与原始文件计算逐元素一致，所有预测有限。该文件组独立于既有肝来源和Visium结果。

新服务器从肺样本切片独立重新拟合，上述比较的 207 个归档数组与本地最大差为 `1.78e-15`。`python -B pairing/verify.py` 使用 Cuomo 原始终点逐组核查肺实验全部 206 个预测数组。[跨平台回执](server-replay.json)
