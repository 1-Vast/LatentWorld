"""Export only curriculum inference weights, with the training ledger as authority."""
import json
from pathlib import Path

import torch

from family_tasks import FAMILIES
from sources import sha,write
from training import SEEDS


def export(exclude):
    report = json.loads(Path('evidence',f'families_{exclude}.json').read_text())
    weights,parents = [],{}
    for seed in SEEDS:
        p = Path('families')/f'{exclude}_curriculum_{seed}.pt'
        parents[p.name] = sha(p)
        assert report[p.name]['weights']==parents[p.name]
        state = torch.load(p,map_location='cpu',weights_only=True)
        weights.append({k[4:]:v for k,v in state.items() if k.startswith('net.')})
    folder = Path('models')
    folder.mkdir(exist_ok=True)
    checkpoint = folder/('population_'+exclude+'.pt')
    torch.save(dict(format='lcwm.paired.population.v1',seeds=list(SEEDS),weights=weights,
                    exclusion=exclude,parents=parents),checkpoint)
    return dict(path=str(checkpoint),sha256=sha(checkpoint),source=parents)


if __name__=='__main__':
    write('evidence/population_models.json',{f:export(f) for f in (*FAMILIES,'none')})
