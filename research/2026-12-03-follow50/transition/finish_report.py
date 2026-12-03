import hashlib,json,re
from pathlib import Path
from statistics import mean
import numpy as np
from study import raw,region,groupscore,drug,x,y,a,b,role,bg
def load(p):
    return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()
fix=load('fixed/lock.json')['rounds']
fold=[load(f'fold{k}/lock.json')['rounds'] for k in range(5)]
names=['用整药交叉拟合的误差校准起点、时长与剂量','给第二段延续专用残差截距','按细胞系校准剩余均值','加剂量加权的分子描述主轴','加邻近药的局部校正','用重复间协方差选状态方向','加有界当前状态×动作误差校正','加培养背景×动作误差校正','记忆首段产生的 RNA 变化','由首段 RNA 变化调节当期动作','用整药交叉拟合的校正中态训练第二步','按重复间协方差与分半噪声收缩输出误差','训练损失对药物做均衡加权','把输出误差向可靠低秩方向收缩','按候选动作在训练中的相似度收缩校正']
out=['# 15 轮新增研发记录','','每次只把一个新因素加到上轮开发集保留的模型。综合指标以旧乘性转移为 1，越小越好。下表给出历史划分的数值以及其他五个外折独立开发的通过数。17 个实际开发选择的每个候选均改变了预测。','','|轮|实际改动|历史开发候选|历史开发原值|历史保留|五折保留|','|---:|---|---:|---:|---|---:|']
for i,(nm,r) in enumerate(zip(names,fix)):
    out.append(f"|{i+21}|{nm}|{r['score']:.6f}|{r['before']:.6f}|{'是' if r['accepted'] else '否'}|{sum(f[i]['accepted'] for f in fold)}/5|")
out+=['','历史开发的最终综合值为 %.6f，其测试结论见[总报告](REPORT.md)。每折每轮的四项误差、收缩值、变化幅度和是否保留在各文件夹的 lock.json，逐孔逐基因预测在相同文件夹的 development.npz。'%load('fixed/lock.json')['final']]
Path('ROUNDS.md').write_text('\n'.join(out)+'\n')
p=Path('REPORT.md')
t=p.read_text().replace('31 万以上处理相关细胞加同期对照具体以原始矩阵复核的 490,250 个细胞为准。','合计回读 490,250 个处理或同期对照细胞。').replace('只加入测试组的共同首段预测变化','只加入训练路径的共同首段预测变化').replace('共同变化基于预测构造，使用测试集合的组成，属于诊断对照。','共同变化是拟合药物首段预测变化的训练均值。两种错换均保留受体的原始起点，只替换由模型预测的首段位移。').replace('见归档预测',f"{np.sqrt(groupscore(np.load('fixed/literal-direct.npz')['single'],y[role=='test'],drug[role=='test'])):.5f}")
t=t.replace('增加了记忆读入等参数的方案尚无进入核心接口的依据。','增加了记忆读入等参数的方案尚无进入核心接口的依据。新残差仅在有实际暴露时长的查询评价，未约束零时长恒等；输出误差的校准也不承担将剂量为零但分子描述非零的任意输入映为相同响应的职责。外部未处理查询使用零剂量和零分子特征。')
p.write_text(t)
archive=Path('archive');archive.mkdir(exist_ok=True)
src=Path('challenge.py').read_text()
prev=src[:src.index('    def K(')]+src[src.index('    def coeff('):]
origin=archive/'challenge-initial.py';origin.write_text(prev)
assert sha(origin)==[s.split()[0] for s in Path('challenges.sha256').read_text().splitlines() if s.endswith('challenge.py')][0]
files=['challenge.py','CHALLENGES.md','archive/challenge-initial.py']
Path('challenges-final.sha256').write_text(''.join(f"{sha(z)}  {z}\n" for z in files))
