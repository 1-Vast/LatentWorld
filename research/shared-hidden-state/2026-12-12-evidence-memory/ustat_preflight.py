"""Gradient, information, mass, role and design checks before trajectory training."""
import numpy as np
import torch

from sources import write
from ustat_data import action,archived
from ustat_fit import setup,batch,fresh,loss,decoded
from ustat_encode import Frozen,check
from ustat_model import MODES,World
import ustat_rank as rank
import ustat_state as op


def rank_check(code,x,key):
    i=np.flatnonzero(x.split=='train')
    unique,start=np.unique(x.origin[i],return_index=True)
    keep=i[start]
    if key=='N':
        assert len(unique)==len(i)
        report=rank.rank_audit(code.moments(x.bags[0][keep]),x.unit[keep])
        write('studies/urank/'+code.code.name+'.json',report)
        return rank.summary(report)
    sizes={}
    for j in i:
        sizes.setdefault(x.schedule[j,0].tobytes(),set()).add(x.origin[j])
    return dict(sources=len(keep),conditions=len(sizes),max_sources_fixed_rule=max(map(len,sizes.values())),
                fixed_rule_full_possible=sum(len(b)>=10 for b in sizes.values()))


def main():
    from pathlib import Path
    setup()
    Path('studies/urank').mkdir(exist_ok=True,parents=True)
    report=dict(Newton_max=check(),rank={},gradient={},identity={})
    x=archived('B')
    for name in ('rna','release','small_61','atlas_61'):
        code=Frozen(name)
        report['rank'][name]=rank_check(code,archived('N'),'N')
        if name!='rna':
            continue
        for key in 'AB':
            report['rank'][key]=rank_check(code,archived(key),key)
        d=batch(code,x,'train')
        first=torch.arange(3)
        obs=d.u.select(first)
        origin=x.bags[0][x.split=='train'][:3]
        for mode in MODES:
            model=fresh(code.code,mode,791)
            v=loss(model,code.code,d,first)
            v.backward()
            assert all(z.grad is not None and z.grad.isfinite().all() for z in model.parameters())
            t=d.v.select(first) if mode=='plugin' else obs
            out=model(t)
            g=torch.autograd.grad(out.end[:,0].sum(),out.first,allow_unused=True)
            transport=all(item is not None and item.norm()>0 for item in g)
            assert transport==(mode not in ('direct','suffix','quartic','detach','unary'))
            if mode=='unary':
                assert g[0].norm()>0 and (g[1] is None or g[1].norm()==0)
            report['gradient'][mode]=[0 if u is None else float(u.norm()) for u in g]
            if mode in ('direct','suffix','quartic','flex'):
                continue
            world=World(code,model)
            initial=world.initial_state(origin)
            assert all(torch.equal(a,b) for a,b in zip(initial,world.step(initial,torch.tensor(action([0]*3)))))
            assert all(torch.equal(a,b) for a,b in zip(initial,world.step(initial,t.schedule[:,0],torch.ones(3,dtype=torch.bool))))
            a,b=world.rollout(initial,t.schedule)
            expected=decoded(out,code.code)
            delta=max(float((world.decode(s)-expected[:,j]).abs().max().detach()) for j,s in enumerate((a,b)))
            assert delta<5e-6,delta
            report['identity'][mode]=delta
            snapshot=tuple(u.clone() for u in a)
            _=world.step(a,t.schedule[:,1].flip(0))
            assert all(torch.equal(u,v) for u,v in zip(a,snapshot))
            # A different suffix cannot change a saved prefix.
            rev=t.schedule.clone()
            rev[:,1]=rev[:,1].flip(0)
            assert all(torch.equal(u,v) for u,v in zip(model.start(t._replace(schedule=rev)),out.first))
            weight=op.compose(model.logits(t.schedule[:,0]),model.logits(t.schedule[:,1]),model.mix)
            exact=op.bernstein(initial,weight,probs=True)
            torch.testing.assert_close(exact,out.end,atol=3e-6,rtol=0)
            assert torch.allclose(op.mass(b),torch.ones(len(b.u1)),atol=3e-6,rtol=0)
    write('evidence/ustat_preflight.json',report)
    print('ok',report['Newton_max'],max(report['identity'].values()))


if __name__=='__main__':
    main()
