# R2.2 Tabula 静态 Smoke 阶段回执

日期：2026-11-30。使用冻结的 10,000 个细胞、2,000 个训练集 Ensembl 基因和 donor/physical-sample 隔离拆分，运行 seeds 7、17、29。输入归一化、特征选择和拆分均在 `results/r22_data_smoke_1` 固定。

## 实际运行

- M0 原始 RNA identity 仅作信息上限参照，测试 RMSE 为 0。
- M1 PCA 使用训练行拟合 24 个主成分。三个 seed 测试 RMSE 为 0.50856、0.50823、0.50826，均值 0.50836。
- M2 标准 AE 使用宽度 64、latent 24、120 步 AdamW。测试 RMSE 为 0.66696、0.69636、0.70083，均值 0.68805。
- M3 masked AE 使用相同容量、15% mask 和 120 步。测试 RMSE 为 0.70585、0.71266、0.70129，均值 0.70660。masked test RMSE 为 0.68292、0.70899、0.71475。
- M4 固定随机程序加训练集线性读出，测试 RMSE 为 0.60216、0.57883、0.56977，均值 0.58358。

原始结果、checkpoint 和运行回执位于 `results/r22_smoke_seed7`、`results/r22_smoke_seed17`、`results/r22_smoke_seed29`，汇总位于 `results/r22_smoke_summary.csv`。本 Smoke 使用全批训练和小步数，目的为验证入口、拆分和数值稳定性，不能作为充分的容量匹配结论。

## 阶段判断

数据入口、donor/sample 隔离和基础训练链路已通过。当前 120 步 AE 的静态重建弱于 PCA，说明该配置仍欠训练或容量/目标不匹配，不能支持自主隐空间优于传统表示的判断。M5 生物程序锚定未执行，因为当前准入资产没有冻结、版本化且可核验的生物程序成员资源。M6 State SE-600M 未执行，因为本地没有可核验的冻结 checkpoint。

Pilot-A 扩容必须先增加匹配训练预算并保留验证曲线，随后才进入 Cuomo/Jerber 预测 Probe。

## Reactome 程序锚定试跑

Reactome 98 的固定人类非 IEA 程序矩阵在同一 Tabula 冻结输入上训练三个种子。生物程序锚定测试 RMSE 为 `0.53907 ± 0.00129`，同一程序大小与面板覆盖的随机固定程序为 `0.54174 ± 0.00059`。平均改善约 0.00267，即约 0.5%，低于预设 5% 实用效应门槛。该试验使用静态重建目标，不能证明程序锚定改善后续状态预测。

Reactome 版本、映射哈希和成员清单来自 `results/reactome_panel/program_manifest.json`。远程打包回传为 `results/reactome_evidence.tgz`，SHA-256 为 `d69ef48ee9da78f4fe74988abe3236eab176161223dade3bbd362a16a23ff907`。
