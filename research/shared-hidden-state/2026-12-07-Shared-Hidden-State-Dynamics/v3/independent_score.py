import csv,json,math,hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent

def read_csv(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

def weighted(rows, column):
    cultures=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in rows:
        cultures[row['culture']][row['trajectory']][row['edge']].append(float(row[column]))
    return mean(mean(mean(mean(draws) for draws in events.values()) for events in routes.values())
                for routes in cultures.values())

def subset(rows, role, group):
    return [row for row in rows if row['role']==role and group in ('all',row['culture'],row['culture'].split('/')[0])]

def main():
    e=root/'evidence'; errors=[]
    baseline=json.loads((e/'e00/reader.json').read_text()); rows=read_csv(e/'e00/reader_edges.csv')
    for role, groups in baseline['score'].items():
        for group, receipt in groups.items():
            keep=subset(rows,role,group)
            for metric,target in receipt['mse'].items(): errors.append(abs(weighted(keep,metric)-target))
            values=receipt['mse']; ref=min(values['start'], values['swapped']); gain=ref-values['observed']
            if gain>0: errors.append(abs((ref-values['predicted'])/gain-receipt['retention']))
    for row in rows:
        for arm in ('observed','predicted'):
            errors.append(abs(float(row[arm])-(float(row['phase_mean_state'])+float(row[f'{arm}_state_energy'])-2*float(row[f'{arm}_state_alignment']))))
    noise=json.loads((e/'e01/noise_decoupling.json').read_text()); rows=read_csv(e/'e01/noise_edges.csv')
    for task, roles in noise['score'].items():
        for role, groups in roles.items():
            for group, receipt in groups.items():
                name=group.split('/',1)[1] if '/' in group else group
                keep=subset([row for row in rows if row['task']==task],role,name)
                for arm, value in receipt['mse'].items(): errors.append(abs(weighted(keep,arm)-value))
    diagnostics=json.loads((e/'e02_e04/diagnostics.json').read_text()); rows=read_csv(e/'e02_e04/per_edge.csv')
    for role, groups in diagnostics['score'].items():
        for group, arms in groups.items():
            keep=subset(rows,role,group)
            for arm,v in arms.items():
                use=[row for row in keep if row['arm']==arm]
                errors.append(abs(math.sqrt(weighted(use,'mse'))-v['rmse']))
                errors.append(abs(weighted(use,'alignment')-v['alignment']))
    manifest=root.parent/'v1/evidence/split_manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==baseline['split_sha256']==noise['split_sha256']==diagnostics['split_sha256']
    assert max(errors)<2e-12
    (e/'verification.json').write_text(json.dumps(dict(checks=len(errors),max_abs_error=max(errors),tolerance=2e-12),indent=2)+'\n')

if __name__=='__main__': main()
