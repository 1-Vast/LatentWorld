# R01–20 开环分布预测

每轮在两个研究分别拟合。两个来源均使用 120 次优化更新，共 40 次拟合。分数是开发集两步终点切片 Wasserstein 距离，培养组等权，越低越好。每个族按各自开发结果冻结，外测数据不参与候选选择。

| 轮次 | 唯一实验配置 | Cuomo | Jerber |
|---|---|---:|---:|
| R01 | `gaussian_cfm` | 0.71506 | 0.51540 |
| R02 | `state_cfm` | 0.77658 | 0.60954 |
| R03 | `gaussian_swd` | 0.70402 | 0.51867 |
| R04 | `state_swd` | 0.71638 | 0.65497 |
| R05 | `gaussian_joint` | 0.70622 | 0.50917 |
| R06 | `state_joint` | 0.76377 | 0.61458 |
| R07 | `state_mean` | 0.77000 | 0.60360 |
| R08 | `state_mean_sd` | 0.77320 | 0.60535 |
| R09 | `state_roll` | 0.74002 | 0.55849 |
| R10 | `state_mean_roll` | 0.75193 | 0.55763 |
| R11 | `state_mean_sd_roll` | 0.74777 | 0.55313 |
| R12 | `gaussian_roll` | 0.72303 | 0.51272 |
| R13 | `direct_cfm` | 0.82095 | 0.60209 |
| R14 | `direct_swd` | 0.79014 | 0.61521 |
| R15 | `direct_joint` | 0.79892 | 0.59180 |
| R16 | `direct_mean` | 0.75709 | 0.58716 |
| R17 | `direct_mean_sd` | 0.75800 | 0.58438 |
| R18 | `direct_noise` | 0.80696 | 0.50102 |
| R19 | `state_mean_sd_roll_euler2` | 0.74520 | 0.55353 |
| R20 | `state_mean_sd_roll_euler8` | 0.74908 | 0.55280 |
