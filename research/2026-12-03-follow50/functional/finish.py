from pathlib import Path
from itertools import product
import hashlib,json
from collections import defaultdict
import numpy as np
from model import Data
from run import OUTER
from audit import independent,source_grid
from study import ROOT,dump
d=Data()
q=json.load(open('summary.json')); rows=json.load(open('test/groups.json')); locks=json.load(open('lock.json'))
source=source_grid(); fs=json.load(open('support_fixed.json')); maxerr=[]; checked=0
with np.load('test/support_fixed.npz') as data:
    saved=set()
    for label,tab in fs['by_line'].items():
        for mode in ('own','wrong','common'):
            for g in range(7):
                values=[]
                for fold,tr,he in OUTER:
                    if g not in he:continue
                    for i,(a,y) in enumerate(source[g]):
                        key=f'{label}_{fold}_{g}_{mode}_{i}'
                        arr=data[key];saved.add(key)
                        assert arr.shape==(6 if label.endswith('_3') else 1,len(a))
                        values.append(np.mean([independent(y,p) for p in arr],0))
                        checked+=len(arr)
                maxerr.append(np.max(np.abs(np.mean(values,0)-tab[str(g)][mode])))
    assert saved==set(data.files)
assert max(maxerr)<1e-10
dec={}
for subgroup,valid in [('six',tuple(range(6))),('seven',(6,))]:
    dec[subgroup]={}
    for k in ('own_additive','old_common','skip','swap_update','swap_whole','tuned_common','direct'):
        vals=[]
        for g in valid:
            scores=[]
            for r in rows:
                if r['g']!=g:continue
                p0=np.array(r['pred'][k]);p=np.array(r['pred']['open'])
                h0=r['scores'][k][0];h=r['scores']['open'][0]
                scores.append([not np.array_equal(abs(p0-p0.max())<=1e-9,abs(p-p.max())<=1e-9),max(h-h0,0),max(h0-h,0),r['scores']['open'][1]-r['scores'][k][1]])
            vals.append(np.mean(scores,0))
        vals=np.array(vals)
        ci=np.percentile(vals[np.array(list(product(range(6),repeat=6)))].mean(1)[:,3],[2.5,97.5]).tolist() if len(vals)==6 else None
        dec[subgroup][k]=dict(change_corrected_harmed_regret=vals.mean(0).tolist(),better_regret=int((vals[:,3]<-1e-12).sum()),worse_regret=int((vals[:,3]>1e-12).sum()),tie_regret=int((abs(vals[:,3])<=1e-12).sum()),line_bootstrap_mean_regret_percentiles=ci)
assert dec['six']['skip']['change_corrected_harmed_regret'][0]==0
hashes={}
for p in [Path('summary.json'),Path('test/groups.json'),Path('support_fixed.json'),Path('test/support_fixed.npz'),Path('lock.json'),Path('raw/relay.json')]:
    hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
nrows={k:sum(x['g'] in valid for x in rows) for k,valid in [('six',tuple(range(6))),('seventh',(6,))]}
dump('verification.json',dict(primary_metric_reconstructions=q['score_sets'],primary_max_error=q['independent_metric_max'],held_information_erased_and_refit_max=q['reload_poison_max'],support_metric_vectors_recomputed=checked,support_byline_error=float(max(maxerr)),group_fold_counts=nrows,retained=dec,hashes=hashes))
names=['增大状态残差幅度','按训练群体首段响应选择 RNA 轴','增加训练中实测中态的权重','放松第一段转移正则','收缩到主要功能响应方向','提高径向状态核权重','引入二阶状态调制','放大首段群体特异更新','增加同对照组内成对监督','优先拟合接近最优的动作','引入训练系同时联合的功能读出','引入训练系单药功能读出','在响应相似的训练动作间共享','融合起点和中态相似性','按动作间响应变异调整修正','归一化隐状态的长度','拟合动作对的方向及幅度','压缩训练状态覆盖较差处的修正','稳健估计共同动作响应','调低功能读出正则']
buf=['# R01–R20 开发记录','', '每行从本折上一轮保留的配置出发。原六条共有 15 种双留出划分，第七条另行冻结一次。表内计数只统计开发集目标降低的次数，共有 16 个相关划分。外层测试从未用于接受本轮候选。完整参数、变更幅度和每折接受结果见 [lock.json](lock.json)。','','| 轮次 | 本轮改变 | 开环接受折数 | 第七线训练折接受 | 直达接受折数 | 开环最小开发预测改变量（最大绝对差） |','|---|---|---:|---|---:|---:|']
for i,title in enumerate(names):
    t=[x['open']['trace'][i] for x in locks.values()]
    r=[x['direct']['trace'][i] for x in locks.values()]
    buf.append(f"| {i+1} | {title} | {sum(j['accepted'] for j in t)}/16 | {'是' if locks['new_line']['open']['trace'][i]['accepted'] else '否'} | {sum(j['accepted'] for j in r)}/16 | {min(j['prediction_change'] for j in t):.6g} |")
buf.extend(['','每个折里开环和同预算直达均有 20 次实际改变预测的候选。开环每个折最终保留 5–12 项。直达用起点 RNA 的特征变换替代四个只对推演中态有效的参数，两个模型的搜索次数相等。两个分支都未启用预先设置的退化候选回退。',''])
Path('ROUNDS.md').write_text('\n'.join(buf))
print('support',checked,max(maxerr));print('changes',nrows)
for k,v in dec['six'].items(): print(k,v)
