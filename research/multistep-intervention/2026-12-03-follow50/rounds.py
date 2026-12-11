from pathlib import Path
import json
import re

def tab(slug):
    return [s for s in (Path(slug)/'ROUNDS.md').read_text().splitlines() if s.lstrip().startswith('|')]
def locks(mode):
    return [json.loads((Path('system')/f'{j}-{mode}/lock.json').read_text()) for j in range(3)]
labels=['按训练线校准起点 RNA 平台偏移','提高配对预训练隐特征的权重','提高训练域状态背景分支的权重','提高状态与第二动作的乘性交互权重','提高两种用药格式效用差的监督','提高候选动作相对功能的监督','提高从自身预测状态续推的监督','提高 RNA 轨迹相对功能终点的损失权重','放大当前状态对平均功能的修正','提高按选择损失训练的权重','加强真实耐受中态重启的辅助训练','按 RNA 三重复的方差加权监督','提高本过程 RNA 进度坐标的权重','加强向训练共同响应收缩','提高训练起点噪声强度']
def write():
    a=locks('open');b=locks('direct')
    result=['# 50 轮逐次改进及选择记录','','三条研发线各自从上一轮在开发集保留的配置继续。总轮数按新设计计，同一设计跨生物划分重复拟合不另加轮数。第 1–20 轮及 36–50 轮共用肺癌研究，按实际细胞系计证据。','','## R01–20 · 实测功能与首段特异更新','','详细划分与判据见[功能研究记录](functional/ROUNDS.md)。','',*tab('functional'),'','## R21–35 · 交叉拟合与培养重复特异转移','','详细划分与判据见[续推研究记录](transition/ROUNDS.md)。','',*tab('transition'),'','## R36–50 · 完整状态、时间、原生共享转移与功能读出','','三组互不重叠外折各用训练内开发集决定是否接受，表中给出通过的折数与候选值。变化量指六组搜索里最小的一次开发预测最大绝对变化；前两列分别用开环及同预算直达。','','| 轮 | 变动 | 候选值 | 开环接受折数 | 直达接受折数 | 最小预测变化 |','|---:|---|---:|---:|---:|---:|']
    for j,name in enumerate(labels):
        x=[v['rounds'][j] for v in a];y=[v['rounds'][j] for v in b]
        result.append(f"| {36+j} | {name} | {x[0]['value']:g} | {sum(z['accepted'] for z in x)}/3 | {sum(z['accepted'] for z in y)}/3 | {min(z['change'] for z in x+y):.7g} |")
    result+=['','开发综合损失由四个 RNA 阶段误差、功能选择损失与协议差组成。三个开环折起点至最终值分别为 '+ '、'.join(f"{z['start']:.5f} → {z['selected']:.5f}" for z in a)+'。这些是选择用分数。独立确认见[原生实验报告](system/REPORT.md)。','']
    Path('ROUNDS.md').write_text('\n'.join(result))
if __name__=='__main__':write()
