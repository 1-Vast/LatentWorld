# 可恢复动作状态。实验与复算协议

## 状态接口

同一切点只生成一次状态。冻结后段分别从该状态接受两份动作日程，输出两臂的预测。开环只使用合法前史。实测更新读取切点观测后，继续调用同一后段。报告分别评价事实臂、实测分支均值差及仍可观测时的切点代理量。独立单位分别为光脉冲采集日、Howard 培养板和 RNA 谱系。

## 三种实测检验

- **光脉冲。** 一分钟转移保留当前读数、前一分钟读数、两个慢平滑分量和两个近期光暴露分量。用其余日期的单脉冲或全暗窗口拟合冻结后段。早期修正只依据切点以前的预测残差。静态单方向按源日残差变化估计，动作单方向按冻结后段对光与暗的读出差敏感度估计。比较分别在第一个或第二个动作时刻给光，两时刻间距为 6 或 12 分钟。窗口按距上一脉冲的整分钟年龄匹配。每个日期整体留出，同日配对窗口不增加独立样本数。采集时钟、数据来源及作者映射沿用前一轮。[六个原始日期与数据来源](../2026-12-12-conditioned-memory/PROTOCOL.md)
- **Howard。** 浅层五张板训练早期计数到切点暴露修正的映射。观察窗为最后一次实际切前成像前 76 至 51 小时，训练代理量来自切前 27 至 2 小时的计数残差及冻结轨迹的灵敏度。两张深板留出，评价实际停止和继续给药。原线性和反馈动力学系数冻结。另在同板同菜单内错换修正，并把两臂预测修正分解为共同项和动作交互项。菜单行可以复用物理孔，技术读数与行数均不增加独立培养板数。[板、物理孔和真实动作时钟](../../multistep-intervention/2026-12-11-serial-dose-state/DATA_PROTOCOL.md)
- **RNA 与姐妹药筛。** CHLA-9 和 A673 各分析两条完整留出谱系，并遍历所有合法成对留出。仅用源谱系建立两维 RNA 坐标及共享阶段转移。一半药物用于估计状态修正方向并互换半菜单，读出按药物在来源谱系拟合。另一半药物的留出谱系功能值用于评分。以同预算全 RNA 直达、共同响应和实测切点为对照。阶段实际小时未知。功能重复为技术重复。[数据与谱系键](../../shared-hidden-state/2026-12-11-query-shift-state/PROTOCOL.md)

## 授权服务器复算

当前归档目录包含可公开复核的程序、汇总表和校验清单。输入面板及含完整预测的运行目录位于授权服务器。以下命令写入独立复算目录，校验清单核对原归档。

```bash
D=/root/autodl-tmp
cd "$D/lcw_recoverable_action_state_20261212"
H="$D/lcw_serial_dose_state_20261211"
O="$D/lcw_conditioned_memory_20261212"
A="$D/lcw_query_shift_state_20261211/inputs"
P=/root/miniconda3/bin/python
export PYTHONPATH="$O:$H"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B optical_rollin.py "$O/data/optical_bridge" runs/check/optical
"$P" -B optical_rollin.py "$O/data/optical_bridge" runs/check/optical_refit
"$P" -B functional.py "$H/panels/howard_trajectories.npz" "$H/panels/manifest.json" \
  "$H/runs/frozen/summary.json" "$H/runs/branch/summary.json" runs/check/functional_final
"$P" -B rna_function.py "$A" runs/check/rna_final
"$P" -B rna_function.py "$A" runs/check/rna_final_refit
"$P" -B verify.py runs/check
sha256sum -c archive.sha256
```

`verify.py` 独立回放光脉冲转移、核验投影与逐日分支误差，复算 Howard 的独立动作交互贡献，并核对 RNA 药物双差及重拟合结果。[复核回执](verification.json) · [归档指纹](archive.sha256)
