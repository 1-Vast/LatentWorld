"""Write an isolated research checkout with an opt-in v4 CLI backend."""
import argparse
import shutil
from pathlib import Path


def install(root, dest):
    dest.mkdir(parents=True,exist_ok=False)
    shutil.copytree(root/'src',dest/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(root/'main.py',dest/'main.py')
    shutil.copyfile(Path(__file__).with_name('path_batch.py'),dest/'src/world/path_batch.py')
    def edit(path, replacements):
        s=path.read_text(encoding='utf8')
        for old,new in replacements:
            if s.count(old)!=1:
                raise ValueError(f'expected one matching line in {path}: {old}')
            s=s.replace(old,new)
        path.write_text(s,encoding='utf8')
    edit(dest/'main.py',[
        ("else: q.add_argument('--horizon',type=int,default=2)",
         "else:\n            q.add_argument('--horizon',type=int,default=2)\n            q.add_argument('--path-batching',choices=('serial','group','fuse','cache'),default='serial')"),
        ('horizon=a.horizon)','horizon=a.horizon,path_batching=a.path_batching)')])
    edit(dest/'src/world/trajectory.py',[
        ('config=TrainConfig(),*,horizon=2):',"config=TrainConfig(),*,horizon=2,path_batching='serial'):"),
        ('    history=[];best=',"""    from tempfile import TemporaryDirectory
    from .path_batch import FrozenRows, path_objective, supports
    folder=cache=None
    if path_batching=='cache' and supports(model,a,config):
        folder=TemporaryDirectory()
        cache=FrozenRows(folder.name,model,a,stats,config,device,np.flatnonzero(a.splits!='test'))
    def objective(chains, generator):
        return path_objective(model,a,chains,stats,config,device,generator,path_batching,cache)
    history=[];best="""),
        ('torch.stack([_path_loss(model,a,s,stats,config,device,rng) for s in samples]).mean()','objective(samples,rng)'),
        ('torch.stack([_path_loss(model,a,s,stats,config,device,vrng) for s in valid]).mean()','objective(valid,vrng)'),
        ('    return history','    if folder is not None:\n        cache.arrays.clear()\n        folder.cleanup()\n    return history')])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();install(a.root,a.dest)
