import importlib.util, json, sys
from pathlib import Path
import torch
base=Path('/root/autodl-tmp/lcw_core_release_20261203')
sys.path.insert(0,str(base/'released'))
here=Path(__file__).parent
for name in ('first_leg_evaluation','trajectory_evaluation'):
    full='src.world.'+name
    spec=importlib.util.spec_from_file_location(full,here/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    sys.modules[full]=module
    spec.loader.exec_module(module)
torch.set_num_threads(1)
study=base.parent/'lcw_etg20_20261203'/'scaling'
out=module.evaluate_rollout(study/'base.pt',study/'edges.npz')
# Replay the frozen baseline in the same Python process, with identical threads and arguments.
spec=importlib.util.spec_from_file_location('src.world.legacy_release',base/'baseline'/'src'/'world'/'trajectory_evaluation.py')
before=importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)
baseline=before.evaluate_rollout(study/'base.pt',study/'edges.npz')
def equal(old,new):
    if isinstance(old,dict): return sum(equal(v,new[k]) for k,v in old.items())
    if isinstance(old,list):
        assert len(old)==len(new)
        return sum(equal(a,b) for a,b in zip(old,new))
    assert old==new,(old,new)
    return 1
verified=equal(baseline,out)
print(json.dumps(dict(legacy_values_verified=verified,horizons={k:{s:v['all_methods_matched'] for s,v in h['measured_restart_control'].items()} for k,h in out['horizons'].items() if 'measured_restart_control' in h}),indent=2))
