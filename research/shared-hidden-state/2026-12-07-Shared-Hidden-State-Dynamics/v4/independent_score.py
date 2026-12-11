import csv
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json
import math

root=Path(__file__).resolve().parent
source=root/'evidence/natural_final/per_edge.csv'
with source.open(newline='') as stream:
    rows=list(csv.DictReader(stream))
assert len(rows)==3*4*3*76
arm_names=('pca','reconstruction','response','shuffled')
metrics=('observed','predicted','common','direct','phase_state','persistence_state','swapped',
         'shared_recursive','shared_direct','shared_recursive_rank4')

def grouped(rows,key):
    cultures=defaultdict(lambda: defaultdict(list))
    for row in rows:
        cultures[row['culture']][row['trajectory']].append(float(row[key]))
    return mean(mean(mean(vals) for vals in t.values()) for t in cultures.values())

results={}
for fraction in ('0.25','0.5','1.0'):
    results[fraction]={}
    for role in ('development','historical_dev'):
        results[fraction][role]={}
        for arm in arm_names:
            group=[r for r in rows if (r['fraction'],r['role'],r['arm'])==(fraction,role,arm)]
            by_seed={seed:[r for r in group if int(r['seed'])==seed] for seed in (7,17,29)}
            assert len({tuple(r['edge'] for r in batch) for batch in by_seed.values()})==1
            categories={'all':group}
            categories.update({study:[r for r in group if r['study']==study] for study in ('Cuomo','Jerber')})
            categories.update({c:[r for r in group if r['culture']==c] for c in sorted({r['culture'] for r in group})})
            results[fraction][role][arm]={k:dict(edges=len(data)//3,
                rmse={m:math.sqrt(grouped(data,m)) for m in metrics},
                alignment={m:grouped(data,m+'_alignment') for m in ('observed','predicted')},
                energy={m:grouped(data,m+'_energy') for m in ('observed','predicted')}) for k,data in categories.items()}
            results[fraction][role][arm]['seed_rmse']={str(seed):{m:math.sqrt(grouped(data,m)) for m in metrics}
                                                       for seed,data in by_seed.items()}
for row in rows:
    for arm in ('observed','predicted'):
        assert abs(float(row['phase_state'])+float(row[arm+'_energy'])-2*float(row[arm+'_alignment'])-float(row[arm]))<1e-12
(root/'evidence/natural_summary.json').write_text(json.dumps(results,indent=2)+'\n')
for budget, roles in results.items():
    for role, estimates in roles.items():
        for arm,groups in estimates.items():
            values=groups['all']['rmse']
            print(budget,role,arm,*(round(values[m],5) for m in ('predicted','common','shared_recursive','shared_direct','shared_recursive_rank4')))
