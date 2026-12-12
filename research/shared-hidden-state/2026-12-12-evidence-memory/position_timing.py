"""Summarize independent resource traces. Wall clocks are deliberately outside bitwise matching."""
import csv
import json
from pathlib import Path

from sources import sha


def all_methods(folder):
    p=folder/'log/position_profile.json'
    data=json.loads(p.read_text())
    assert data['script']==sha(folder/'placement_profile.py')
    logs=[json.loads((folder/f'log/position_main_{d}_cpu.json').read_text()) for d in (1,2,3)]
    query=[*json.loads((folder/'log/position_main_query.json').read_text()).values()]
    for key,r in data['methods'].items():
        members=r['members']
        fields=dict(method=key,params=r['parameters_per_seed'],step_mac=r['train_linear_mac'],
                    step_mac_including_multiply=r['train_linear_mac_equiv'],saved_bytes=r['largest_saved_storage_bytes'],
                    train_seconds=sum(t['clock'][k][-1] for t in logs for k in members),
                    peak_rss_kib=max(t['peak_rss_kib'] for t in logs),
                    original_query_ms=1000*sum(t[k] for t in query for k in members)/len(query))
        for label,report in r['query'].items():
            fields[label+'_mac']=report['linear_mac']
            fields[label+'_ms']=1000*report['cpu_seconds']
        yield fields


if __name__=='__main__':
    rows=[]
    for name,root in [('first',Path('.')),('replay',Path('replay'))]:
        rows.extend(dict(run=name,**r) for r in all_methods(root))
    known={r['method']:r for r in rows if r['run']=='first'}
    for row in rows:
        for key in row:
            if key.endswith('_mac') or key in ('step_mac_including_multiply','saved_bytes','params'):
                assert row[key]==known[row['method']][key]
    with Path('evidence/placement_runtime.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
