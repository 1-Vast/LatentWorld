"""Fit the unmodified release baseline on original biological training paths."""
from pathlib import Path
import torch
from src.world.training import TrainConfig,read
from src.world.trajectory import fit_transition
from sources import HOME,EDGES,write,sha
from training import SEEDS

PARENT = HOME/'lcw_state_law.6orkOt2q/tabula-parent.pt'
OUTPUT = Path('native')


if __name__=='__main__':
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=False)
    log = dict(parent=sha(PARENT),archive=sha(EDGES),torch=torch.__version__,fits={})
    for seed in SEEDS:
        print('starting',seed,flush=True)
        out = OUTPUT/f'release_{seed}.pt'
        cfg = TrainConfig(device='cuda',seed=seed,steps=1000,batch=8,cap=64,eval_every=50)
        result = fit_transition(str(EDGES),str(PARENT),str(out),cfg,horizon=2,path_batching='cache')
        ckpt = read(str(out),'cpu')
        assert ckpt['parent_hash']==log['parent'] and ckpt['archive_hash']==log['archive']
        assert len(ckpt['history'])==20 and ckpt['stage']=='base_transition'
        best = min(ckpt['history'],key=lambda r:r['validation'])
        log['fits'][seed] = dict(best=best,history=ckpt['history'],sha256=sha(out))
        write('evidence/native_fit.json',log)
        print('finished',seed,best,flush=True)
