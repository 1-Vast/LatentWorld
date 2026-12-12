# 原文迁移试验的复算说明

[研究判断](REPORT.md) · [四篇原文和推导](FOUR_PAPERS.md) · [RNA 试验](DIRECTION_RESULTS.md) · [四臂试验](BRANCH_RESULTS.md) · [跨后代与读出核查](MEASUREMENT_CHECKS.md)

每次都从授权服务器的研究目录 `/root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV` 执行。新运行子目录由 [replay_orientation.sh](replay_orientation.sh) 随机创建。保留原始输入、已锁预算与对照清单。不会覆盖已经封存的模型和预测。独立运行在同一主机、相同依赖上重建。结果文件在相同代码环境下逐字节核对，计时另报。这只验证实现与重放。

## 最短复现命令

```bash
cd /root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV
bash replay_orientation.sh branch
bash replay_orientation.sh biddy
```

第一条任务从经核对的孔和时钟表重新拟合原版、边界和新增方向目标。若要从源表重新构造输入，先在空目录执行[四臂的原始步骤](POSITION_RUN.md)。[原表和基线](POSITION_RESULTS.md)单独列预算、实测重启和清除历史。这里固定其分组和盲推规则。预算冻结在[分支时间上限](evidence/branch_budget.json)，没有按测试表现再次选步数。

第二条任务重新读取 Biddy 的 157,238,222 字节 CoSpar 对象、继承的命运对照和原生 FateWorld 源码。先重建分组和面板，检查盲推输入不含后代标注。新网络的 13 种配置、5 个种子和 5 个折分别拟合。先封存盲推，后开放中态测量，最后评分。读出的岭与核函数只使用相应训练支持。训练次数、测试标签、同一次推演共享哪些信息详见[预先声明](DIRECTION.md)。[旧权重诊断](biddy_state.py)读取既有服务器档案。执行旧诊断与新拟合的用途不同。

[复算回执](evidence/orientation_recipe.json)含独立目录名、脚本和每份校验清单的摘要。四臂 110 个主文件及 3 个独立评分文件匹配。Biddy 从数据到读出 82、413、6、26、36、2 个文件分别匹配，总计 565 个。文件包含脚本和清单，这些个数不是生物学重复数。

## 两项只改计分或末态的附加对照

在刚完成的 Biddy 独立目录执行。将下列 `run` 设为脚本打印的目录。输入均为上一步重新拟合得到的文件。末态投影先预测、后评分。验证集或留出真值不参与末态改写。

```bash
set -euo pipefail
root=/root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV
test -n "${run:?Set run to the NEW directory printed above}"
test -d "$run/studies/direction/biddy/readout"
test ! -e "$run/studies/head_constraint"
task=biddy
cd "$root"
cp SIBLINGS.md sibling_cells.py sibling_score.py HEAD_CONSTRAINT.md head_constraint.py "$run/"
cp evidence/{sibling_check,fixed_head}.sha256 "$run/evidence/"
cd "$run"
source env.sh
sha256sum -c --quiet evidence/{sibling_check,fixed_head}.sha256
export PYTHONPATH=$PWD
V=$D/latentcellworld_validation_20261130/mirror/venv/bin/python
"$V" -B sibling_score.py "$task"
"$V" -B head_constraint.py "$task" predict
"$V" -B head_constraint.py "$task" score
sha256sum -c --quiet "$root/evidence/sib_${task}_artifacts.sha256"
sha256sum -c --quiet "$root/evidence/hproj_${task}_artifacts.sha256"
```

[补充复算](evidence/biddy_extra_recipe.json)的两份清单分别含 6 和 56 项。重复执行上述片段时请给新运行子目录，回执中的目录是已核验的例子。首轮、第二份运行以及本命令重建的结果相同。

## 如何定位问题

- [原始方向约束](direction_fit.py)使用实测间隔的群体差分。没有拟合 DynaVelo 的剪接动力学。没有把 FeatureMAP 的二维投影当作真值。[共同起点错配](direction_specific.py)和[去中心化检验](branch_verify.py)都只使用已生成的预测。
- [四格](evidence/direction_vote.sha256)和[真实分支](evidence/angle_vote.sha256)各有主清单。[训练后修正](evidence/angle_score_final.sha256)只涉及写入分数的路径类型。[主结果](BRANCH_RESULTS.md)记录了独立补充分解的索引勘误。早期有误的方差表在 analysis/angle-initial，不能拿来核对新表。
- [D0 空掩码修订](DIRECTION_RESULTS.md)只影响未训练的中态指标重抽，[读出检查](READOUT_RESULTS.md)将通道范围修为与主分数相同的 128 个。没有因这两项改训练、目标选择或主盲推。
- 输入、完整预测和模型文件都留在远端。若另一环境没有原始目录，先核对 [Biddy 来源](biddy_input.py)、[旧原生依赖](biddy_state.py)、[四臂来源](placement_assemble.py)和[环境](env.sh)。本地是代码和可核验的摘要，不包含一份可离线训练的原始数据副本。
