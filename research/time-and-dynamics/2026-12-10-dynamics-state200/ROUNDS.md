# 两阶段逐轮索引

每行对应一次新开发比较。编号的 I / II 表示研究阶段。变更是提出的候选，父模型、数值、各折接受或回退均见对应账本。

[200轮数值总账](ROUNDS.json) · [计数与源文件摘要](rounds_receipt.json)

## 阶段1

|轮次|路线|提案|
|---|---|---|
|I-001|BC-LFD|frequency=(1, 0, 0)|
|I-002|BC-LFD|frequency=(0.5, 0.5, 0)|
|I-003|BC-LFD|frequency=(0, 1, 0)|
|I-004|BC-LFD|frequency=(0.2, 0.55, 0.25)|
|I-005|BC-LFD|frequency=(0.15, 0.2, 0.65)|
|I-006|BC-LFD|rank=4|
|I-007|BC-LFD|rank=8|
|I-008|BC-LFD|rank=16|
|I-009|BC-LFD|rank=24|
|I-010|BC-LFD|rank=32|
|I-011|BC-LFD|bound=none|
|I-012|BC-LFD|bound=clip_end|
|I-013|BC-LFD|bound=damped|
|I-014|BC-LFD|bound=tangent|
|I-015|BC-LFD|bound=positive_rate|
|I-016|BC-LFD|integrator=('euler', 1)|
|I-017|BC-LFD|integrator=('euler', 2)|
|I-018|BC-LFD|integrator=('euler', 4)|
|I-019|BC-LFD|integrator=('mid', 2)|
|I-020|BC-LFD|integrator=('heun', 2)|
|I-021|BC-LFD|read=mean|
|I-022|BC-LFD|read=even|
|I-023|BC-LFD|read=alternating|
|I-024|BC-LFD|read=projection|
|I-025|BC-LFD|read=all_projection|
|I-026|BC-LFD|shrink=0.003|
|I-027|BC-LFD|shrink=0.02|
|I-028|BC-LFD|shrink=0.1|
|I-029|BC-LFD|shrink=0.4|
|I-030|BC-LFD|shrink=1.0|
|I-031|BC-LFD|closure=0.05|
|I-032|BC-LFD|closure=0.2|
|I-033|BC-LFD|closure=0.5|
|I-034|BC-LFD|closure=-0.2|
|I-035|BC-LFD|closure=-0.5|
|I-036|BC-LFD|match=0.015|
|I-037|BC-LFD|match=0.05|
|I-038|BC-LFD|match=0.15|
|I-039|BC-LFD|match=0.4|
|I-040|BC-LFD|match=0.8|
|I-041|BC-LFD|shape=0.04|
|I-042|BC-LFD|shape=0.15|
|I-043|BC-LFD|shape=0.35|
|I-044|BC-LFD|shape=-0.15|
|I-045|BC-LFD|shape=-0.35|
|I-046|BC-LFD|bridge=0.05|
|I-047|BC-LFD|bridge=0.15|
|I-048|BC-LFD|bridge=0.4|
|I-049|BC-LFD|bridge=-0.15|
|I-050|BC-LFD|bridge=-0.4|
|I-051|GG-LDP|static training prefix {'n': 512}|
|I-052|GG-LDP|static training prefix {'n': 1024}|
|I-053|GG-LDP|static training prefix {'n': 2048}|
|I-054|GG-LDP|static training prefix {'n': 4096}|
|I-055|GG-LDP|static training prefix {'n': 8192}|
|I-056|GG-LDP|static training prefix {'n': 16384}|
|I-057|GG-LDP|static training prefix {'n': 32768}|
|I-058|GG-LDP|static training prefix {'n': 65536}|
|I-059|GG-LDP|static training prefix {'n': 98304}|
|I-060|GG-LDP|static training prefix {'n': 112148}|
|I-061|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 32, 'r': 2}|
|I-062|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 32, 'r': 4}|
|I-063|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 32, 'r': 12}|
|I-064|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 64, 'r': 4}|
|I-065|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 64, 'r': 12}|
|I-066|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 96, 'r': 8}|
|I-067|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 128, 'r': 8}|
|I-068|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 128, 'r': 16}|
|I-069|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 256, 'r': 4}|
|I-070|GG-LDP|neighbourhood bandwidth and tangent rank {'k': 256, 'r': 16}|
|I-071|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'std', 'mode': 'local', 'kn': 1}|
|I-072|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'cos', 'mode': 'local', 'kn': 1}|
|I-073|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'raw', 'mode': 'local', 'kn': 3}|
|I-074|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'std', 'mode': 'local', 'kn': 3}|
|I-075|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'cos', 'mode': 'local', 'kn': 3}|
|I-076|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'raw', 'mode': 'eig', 'kn': 1}|
|I-077|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'raw', 'mode': 'eig', 'kn': 3}|
|I-078|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'std', 'mode': 'eig', 'kn': 3}|
|I-079|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'raw', 'mode': 'local', 'kn': 5}|
|I-080|GG-LDP|distance, overlapping neighbourhood or spectrum {'metric': 'std', 'mode': 'local', 'kn': 5}|
|I-081|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.1, 'sub': 1, 'conf': 0.0}|
|I-082|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.25, 'sub': 1, 'conf': 0.0}|
|I-083|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.5, 'sub': 1, 'conf': 0.0}|
|I-084|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.75, 'sub': 1, 'conf': 0.0}|
|I-085|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 1.0, 'sub': 1, 'conf': 0.0}|
|I-086|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.0, 'sub': 2, 'conf': 0.0}|
|I-087|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.25, 'sub': 2, 'conf': 0.0}|
|I-088|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.0, 'sub': 2, 'conf': 1.0}|
|I-089|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.5, 'sub': 2, 'conf': 1.0}|
|I-090|GG-LDP|context-matched unlabeled cells, substep or confidence {'context': 0.0, 'sub': 3, 'conf': 0.5}|
|I-091|GG-LDP|calibrate shared and directional residual strength {'gain': 0.25, 'mix': 0.25, 'alpha': 0.003}|
|I-092|GG-LDP|calibrate shared and directional residual strength {'gain': 0.25, 'mix': 0.5, 'alpha': 0.003}|
|I-093|GG-LDP|calibrate shared and directional residual strength {'gain': 0.25, 'mix': 0.75, 'alpha': 0.03}|
|I-094|GG-LDP|calibrate shared and directional residual strength {'gain': 0.5, 'mix': 0.25, 'alpha': 0.003}|
|I-095|GG-LDP|calibrate shared and directional residual strength {'gain': 0.5, 'mix': 0.75, 'alpha': 0.03}|
|I-096|GG-LDP|calibrate shared and directional residual strength {'gain': 0.75, 'mix': 0.25, 'alpha': 0.003}|
|I-097|GG-LDP|calibrate shared and directional residual strength {'gain': 0.75, 'mix': 0.5, 'alpha': 0.03}|
|I-098|GG-LDP|calibrate shared and directional residual strength {'gain': 0.1, 'mix': 0.8, 'alpha': 0.003}|
|I-099|GG-LDP|calibrate shared and directional residual strength {'gain': 0.35, 'mix': 0.9, 'alpha': 0.003}|
|I-100|GG-LDP|calibrate shared and directional residual strength {'gain': 0.65, 'mix': 0.7, 'alpha': 0.003}|

## 阶段2

|轮次|路线|提案|
|---|---|---|
|II-001|FQPS|basis=functional|
|II-002|FQPS|basis=lag|
|II-003|FQPS|basis=mix|
|II-004|FQPS|basis=difference|
|II-005|FQPS|basis=whiten|
|II-006|FQPS|shape=rank1|
|II-007|FQPS|shape=rank4|
|II-008|FQPS|shape=rank8|
|II-009|FQPS|shape=hybrid|
|II-010|FQPS|shape=complement|
|II-011|FQPS|decay=zero|
|II-012|FQPS|decay=identity|
|II-013|FQPS|decay=half|
|II-014|FQPS|decay=diag|
|II-015|FQPS|decay=residual|
|II-016|FQPS|obs=linear|
|II-017|FQPS|obs=partial|
|II-018|FQPS|obs=stage|
|II-019|FQPS|obs=pair|
|II-020|FQPS|obs=shrink|
|II-021|FQPS|supervise=ref|
|II-022|FQPS|supervise=history|
|II-023|FQPS|supervise=joint|
|II-024|FQPS|supervise=two|
|II-025|FQPS|supervise=late|
|II-026|FQPS|scale=weak|
|II-027|FQPS|scale=strong|
|II-028|FQPS|scale=isotropic|
|II-029|FQPS|scale=unit|
|II-030|FQPS|scale=correlation|
|II-031|FQPS|basis=functional|
|II-032|FQPS|basis=lag|
|II-033|FQPS|basis=mix|
|II-034|FQPS|basis=difference|
|II-035|FQPS|basis=whiten|
|II-036|FQPS|obs=partial|
|II-037|FQPS|obs=stage|
|II-038|FQPS|obs=pair|
|II-039|FQPS|obs=shrink|
|II-040|FQPS|obs=nearest|
|II-041|FQPS|shape=rank1|
|II-042|FQPS|shape=rank4|
|II-043|FQPS|shape=rank8|
|II-044|FQPS|shape=hybrid|
|II-045|FQPS|shape=complement|
|II-046|FQPS|supervise=ref|
|II-047|FQPS|supervise=history|
|II-048|FQPS|supervise=joint|
|II-049|FQPS|supervise=two|
|II-050|FQPS|supervise=late|
|II-051|FQPS|decay=zero|
|II-052|FQPS|decay=identity|
|II-053|FQPS|decay=half|
|II-054|FQPS|decay=diag|
|II-055|FQPS|decay=residual|
|II-056|FQPS|scale=weak|
|II-057|FQPS|scale=strong|
|II-058|FQPS|scale=isotropic|
|II-059|FQPS|scale=unit|
|II-060|FQPS|scale=correlation|
|II-061|FSRS|记忆秩 = 1|
|II-062|FSRS|记忆秩 = 2|
|II-063|FSRS|记忆秩 = 4|
|II-064|FSRS|记忆秩 = 8|
|II-065|FSRS|去除当前可解释的起点成分 = 0.25|
|II-066|FSRS|去除当前可解释的起点成分 = 0.5|
|II-067|FSRS|去除当前可解释的起点成分 = 0.75|
|II-068|FSRS|去除当前可解释的起点成分 = 1.0|
|II-069|FSRS|按真实间隔衰减 = 0.15|
|II-070|FSRS|按真实间隔衰减 = 0.35|
|II-071|FSRS|按真实间隔衰减 = 0.7|
|II-072|FSRS|按真实间隔衰减 = 1.4|
|II-073|FSRS|修正岭强度 = 0.03|
|II-074|FSRS|修正岭强度 = 0.1|
|II-075|FSRS|修正岭强度 = 0.6|
|II-076|FSRS|修正岭强度 = 2.0|
|II-077|FSRS|记忆增量权重 = 0.0|
|II-078|FSRS|记忆增量权重 = 0.25|
|II-079|FSRS|记忆增量权重 = 0.5|
|II-080|FSRS|记忆增量权重 = 0.75|
|II-081|PBS|起点邻域宽度 = 0.08|
|II-082|PBS|起点邻域宽度 = 0.16|
|II-083|PBS|起点邻域宽度 = 0.32|
|II-084|PBS|起点邻域宽度 = 0.64|
|II-085|PBS|成熟度在距离中的权重 = 0.0|
|II-086|PBS|成熟度在距离中的权重 = 0.25|
|II-087|PBS|成熟度在距离中的权重 = 2.0|
|II-088|PBS|成熟度在距离中的权重 = 4.0|
|II-089|PBS|介质匹配惩罚 = 0.0|
|II-090|PBS|介质匹配惩罚 = 0.5|
|II-091|PBS|介质匹配惩罚 = 2.0|
|II-092|PBS|介质匹配惩罚 = 4.0|
|II-093|PBS|中态更新观测宽度 = 0.06|
|II-094|PBS|中态更新观测宽度 = 0.12|
|II-095|PBS|中态更新观测宽度 = 0.25|
|II-096|PBS|中态更新观测宽度 = 0.5|
|II-097|PBS|向共同分布收缩 = 0.05|
|II-098|PBS|向共同分布收缩 = 0.15|
|II-099|PBS|向共同分布收缩 = 0.35|
|II-100|PBS|向共同分布收缩 = 0.65|
