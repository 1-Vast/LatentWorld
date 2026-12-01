# 来源与依赖

本交付在用户提供的 `LatentCellWorld_v4(1).zip` 源码基础上修改。原上传包未附统一开源许可；本文件不替原作者新增许可或更改其权利。对外分发前应核查原项目许可。

Celcomen、V-JEPA、DINO-WM、LeWorldModel、Representation Autoencoders 等论文用于概念研究与方案比较。本次未复制 Celcomen 官方 GPL-3.0 实现，也未捆绑其权重或数据；当前结构化程序转移是独立实现，不声称等同原论文模型或继承其识别定理。

NumPy、PyTorch、AnnData、h5py、SciPy、RDKit、pytest 通过环境依赖安装，没有将第三方库源码或二进制打包进交付。各依赖的许可证以其发行包为准。

调研文档链接的公开数据和知识库保留各自许可、引用要求与适用范围。下载链接不等于所有原始数据均开放，公开可读取也不等于允许所有商业用途。交付包不含公共研究的表达矩阵、受限数据、第三方 checkpoint 或访问凭据。`validation` 生成的数据是抽象数值 fixture，不是人体样本。
