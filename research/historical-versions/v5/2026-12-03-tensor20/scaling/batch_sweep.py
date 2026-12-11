"""Projected CP pressure sweep. Report the largest tested batch, without extrapolation."""
import argparse
import json
import math
from pathlib import Path

import torch

from bench import timed
from tensor_kernel import project


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--device',default='cuda');arg.add_argument('--out',type=Path,required=True)
    a=arg.parse_args()
    dev=torch.device(a.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    records={}
    gen=torch.Generator(device=dev).manual_seed(933)
    for batch in (128,1024,8192,32768):
        widths=(128,24,4,512)
        z,action,t,y=[torch.randn((batch,s),generator=gen,device=dev) for s in widths]
        factors=[(torch.randn((f,16),generator=gen,device=dev)/math.sqrt(f)).requires_grad_()
                 for f in (512,128,24,4)]
        def objective():
            value=(project(z,action,t,*factors)-y).square().mean()
            return torch.autograd.grad(value,factors)
        stats=timed(objective,dev,3)
        gradients=objective()
        assert all(torch.isfinite(g).all() for g in gradients)
        records[batch]=dict(**stats,items_per_s=batch/stats['median'])
        del z,action,t,y,factors,gradients
    a.out.write_text(json.dumps(dict(device=str(dev),widths=list(widths),rank=16,
                                     synthetic=True,sweep=records),indent=2)+'\n',encoding='utf8')


if __name__=='__main__': main()
