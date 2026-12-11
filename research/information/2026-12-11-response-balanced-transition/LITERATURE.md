# 2025–2026 文献迁移记录

期刊与正式会议分列。报告的实验数字仅用于核对各论文的机制证据。

| 期刊 | 迁移到 LatentWorld 的准则 |
| --- | --- |
| [TALE · TACL 2025](https://aclanthology.org/2025.tacl-1.59/) | 按下游用途分配状态预算。其 9.1 倍压缩依赖低秩和量化，不能据此估计本项目的内存或速度。 |
| [Tri-Level ViT++ · IJCV 2026](https://link.springer.com/article/10.1007/s11263-026-03124-3) | 将压缩预算和输出质量同时度量。由视觉标记冗余得到的结构先验不提供不同时间点的细胞对应关系。 |

| 会议 | 已核实机制和迁移界限 |
| --- | --- |
| [AgentKV · EMNLP 2026，§3.3、表 3、8](https://aclanthology.org/2026.emlp-main.2514.pdf) | 将来自不同使用阶段的代表性查询纳入同一缓存评分。论文同预算、同查询数的 12 个设置平均 22.4→26.6。工具类覆盖上升，思考类覆盖下降。迁移为同一中态保护多个实测动作后缀，逐后缀评分。最差查询目标是本轮另行检验的设计。 |
| [GRKV · EMNLP 2026，式 4、表 3、7](https://aclanthology.org/2026.emlp-main.2199.pdf) | 匹配完整与压缩缓存在多代理查询上的输出，还依赖正则。LatentWorld 将这种模型内配平和独立真值评分各自报告，保留原支持和正质量。 |
| [ToMA · ICML 2025，§4.1、表 1](https://proceedings.mlr.press/v267/lu25v.html) | 代表 token 要覆盖源分布。SDXL 不合并、50%、75% 合并的 FID 分别为 25.27、28.88、58.59，支持按预算画精度曲线。 |
| [PUP 3D-GS · CVPR 2025，式 8–10、表 5](https://openaccess.thecvf.com/content/CVPR2025/papers/Hanson_PUP_3D-GS_Principled_Uncertainty_Pruning_for_3D_Gaussian_Splatting_CVPR_2025_paper.pdf) | 用多个训练视图的渲染敏感度选择保留支撑。同为 74.65 MB 时，空间参数和仅 RGB 的 LPIPS 为 0.2719 和 0.2769。细胞端点只能约束群体混合后的响应，原子响应需额外验证。 |
| [PointWorld · CVPR 2026，补充 A.2 图 2](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Huang_PointWorld_Scaling_3D_CVPR_2026_supplemental.pdf) | 该实验中 10 步成块优于同一个模型按单步反复调用，说明须同时评估强直达。本文依赖可跟踪点，破坏式细胞采样不能沿用一一监督。 |
| [The Risk of KV Cache Compression · NeurIPS 2026，§3–5、附录 A.2](https://arxiv.org/html/2607.01520v2) | 最邻近方法已用原支持正权重匹配多未来查询响应并处理因果压缩。其保矩随机重加权可作同预算对照。同一切点所有后缀须复用同一次抽样，均值无偏与单份状态误差分开报告。本轮未跑随机重加权。 |

逐段推进后在原支持上重组正权原子、通过后向查询控制终点误差，早见 Litterer 与 Lyons。按多个决策的响应选压缩代表也有情景聚类先例。LatentWorld 可以检验的新增问题是，真实群体培养能识别哪些响应方向、一个共同的生物状态压缩如何保留这些方向，以及这一机制是否获得稳定的独立实测收益。[概率求积](https://doi.org/10.1214/11-AAP786) · [问题导向的情景聚类](https://link.springer.com/article/10.1007/s10287-023-00446-2) · [任务相关最优传输](https://doi.org/10.1287/opre.2022.2265)
