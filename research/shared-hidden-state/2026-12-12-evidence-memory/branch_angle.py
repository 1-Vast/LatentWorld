"""A branch-angle falsifier on the locked EKAR split. Never fit the 17-hour plan."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import placement_fit as roles
import placement_forecast as forecast
from placement_model import Model,SEEDS,calendar,objective,setup
from sources import sha,write


DAYS=(1,2,3)
KINDS=('T','O','D')
LOSSES=('base','effect','angle','swap','reverse')
ARMS=(0,1,3)
ROOT=Path('studies/branch_angle')


def centered(z):
    return z-z.mean(-1,keepdims=True)


def angle(p,z):
    norm=p.norm(dim=-1)*z.norm(dim=-1)
    return 2*z.square().mean(-1)*(1-(p*z).sum(-1)/norm.clamp_min(1.e-8))


def auxiliary(p,z,kind):
    if kind=='effect':
        value=(p-z).square().mean(-1)
    elif kind=='swap':
        value=angle(p,z[:,[0,2,1]])
    elif kind=='reverse':
        value=angle(p,-z)
    else:
        assert kind in ('base','angle')
        value=angle(p,z)*(0. if kind=='base' else 1.)
    return .25*value.mean(1).sum()


def prepare(tr):
    x,c,y,w=roles.tensors(tr)
    assert x.shape==(36,3) and set(tr['arm'])==set(ARMS)
    dose=roles.standard(tr,tr['dose'])
    timelines=[calendar(dose,np.full(len(x),a)) for a in ARMS]
    groups=[]
    labels=[]
    for day in sorted(set(tr['day'])):
        for d in sorted(set(tr['dose'])):
            take=np.flatnonzero((tr['day']==day)&(tr['dose']==d))
            assert len(take)==6
            groups.append(take)
            labels.append(torch.stack([(y[rows,-1]-y[rows,1]).mean() for a in ARMS
                           for rows in [take[tr['arm'][take]==a]]]))
    return x,c,y,w,timelines,torch.as_tensor(np.stack(groups)),centered(torch.stack(labels)).detach()


def menu_change(net,x,timelines,indices):
    # One shared prefix. Compare each alternative on the same six starting wells.
    pred=forecast.roll(net,x,timelines)
    return centered((pred[:,:,:,-1]-pred[:,:,:,1])[:,indices].mean(2))


def fit(inputs,kind,loss,output):
    x,c,y,w,timelines,indices,z=inputs
    model=Model(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    states=[]
    clocks=[]
    start=time.process_time()
    for i in range(roles.BUDGET):
        opt.zero_grad(set_to_none=True)
        obj=objective(model(x,c),y,w,False)
        p=menu_change(model,x,timelines,indices)
        aux=auxiliary(p,z,loss)
        (obj+aux).backward()
        opt.step()
        if (i+1)%roles.EVERY==0:
            states.append((model.W.detach().clone(),model.v.detach().clone()))
            clocks.append(time.process_time()-start)
    arrays={k:torch.stack(a).numpy() for k,a in zip(('W','v'),zip(*states))}
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(output,**arrays)
    return clocks


def path(tag,j):
    return ROOT/tag/str(j)


def train(tag):
    clocks={}
    for j in DAYS:
        tr=roles.inputs(tag,j)
        data=prepare(tr)
        dest=path(tag,j)
        dest.mkdir(parents=True,exist_ok=True)
        old=roles.verify(tag,j)
        for kind in KINDS:
            for k in LOSSES:
                key=kind+'_'+k
                f=dest/(key+'.npz')
                t=fit(data,kind,k,f)
                if k=='base':
                    with np.load(old/(kind+'.npz')) as a,np.load(f) as b:
                        for col in ('W','v'):
                            np.testing.assert_array_equal(a[col],b[col])
                clocks[key]=np.array(t)+clocks.get(key,0.)
                print(tag,j,key,round(t[-1],4),flush=True)
    write(ROOT/tag/'weights.json',{str(p):sha(p) for j in DAYS for p in sorted(path(tag,j).glob('*.npz'))})
    write('log/angle_'+tag+'_clock.json',{k:v.tolist() for k,v in clocks.items()})


def budget():
    c=json.loads(Path('log/angle_main_clock.json').read_text())
    limit=min(v[-1] for v in c.values())
    rows={}
    for k,t in c.items():
        assert np.all(np.diff(t)>0.)
        n=int((np.array(t)<=limit+1.e-12).sum())
        assert n>0
        rows[k]=dict(total=t[-1],used=t[n-1],steps=n*roles.EVERY)
    write('evidence/branch_budget.json',dict(limit=limit,limits=rows))


def check_files(f):
    for k,v in json.loads(f.read_text()).items():
        assert sha(k)==v


@torch.no_grad()
def blind(tag,budgeted):
    check_files(ROOT/tag/'weights.json')
    budgets=json.loads(Path('evidence/branch_budget.json').read_text())['limits']
    label='timed' if budgeted else 'full'
    q=roles.read_role('query')
    assert sorted(q)==['dose','x']
    out={}
    errors=[]
    for j in DAYS:
        tr=roles.inputs(tag,j)
        sl=slice((j-1)*21,j*21)
        x=torch.as_tensor(q['x'][sl])
        dose=q['dose'][sl]
        d=roles.standard(tr,dose)
        plans=forecast.plans(d)
        near=forecast.offsets(x.numpy(),dose)[1]
        for kind in KINDS:
            for loss in LOSSES:
                key=kind+'_'+loss
                steps=budgets[key]['steps'] if budgeted else roles.BUDGET
                model=Model(kind).eval()
                with np.load(path(tag,j)/(key+'.npz')) as state:
                    model.load_state_dict({k:torch.as_tensor(state[k][steps//roles.EVERY-1]) for k in ('W','v')})
                cut=None if kind=='D' else model.prefix(x,plans[0][:,:2])
                for op in (['base','clear','swap_h'] if kind=='T' else ['base']):
                    name=key if op=='base' else key+'_'+op
                    donor=near if op=='swap_h' else None
                    pred=forecast.roll(model,x,plans,cut,op=op,donor=donor).numpy()
                    errors.append(forecast.reference(model,x,d,pred,cut,op=op,donor=donor))
                    check=forecast.roll(model,x,list(reversed(plans)),op=op,donor=donor).numpy()
                    np.testing.assert_array_equal(pred,check[:,:,::-1])
                    for arm,t in ((1,2),(2,6),(3,8)):
                        np.testing.assert_allclose(pred[:,:,0,:t],pred[:,:,arm,:t],atol=2.e-10,rtol=0.)
                    out.setdefault(name,[]).append(pred)
    result={k:np.concatenate(v,axis=1) for k,v in out.items()}
    if not budgeted:
        forecast.verify_seal(tag,'blind')
        with np.load(forecast.ROOT/tag/'blind.npz') as prev:
            for kind in KINDS:
                np.testing.assert_array_equal(result[kind+'_base'],prev[kind])
    file=ROOT/tag/(label+'.npz')
    np.savez_compressed(file,**result)
    write(file.with_suffix('.json'),dict(sha256=sha(file),max_reference=max(errors),
          same_as_prior_unmodified=not budgeted,reverse_equal=True,checks=len(errors)))


def smoke():
    rng=np.random.default_rng(205)
    tr=dict(day=np.repeat([1,2],18),dose=np.tile(np.repeat([1.,3.164,10.],6),2),
            values=rng.normal(size=(36,13)),arm=np.tile([0,0,0,0,1,3],6))
    x,c,y,w,ts,i,z=prepare(tr)
    assert z.shape==(6,3)
    gradients={}
    for kind in KINDS:
        net=Model(kind)
        p=menu_change(net,x,ts,i)
        gradients[kind]={}
        for k in LOSSES:
            grad=torch.autograd.grad(auxiliary(p,z,k),net.W,retain_graph=True)[0]
            gradients[kind][k]=float(grad.norm())
            assert (grad.norm()==0).item()==(k=='base')
        shifts=torch.randn_like(p[...,:1])
        torch.testing.assert_close(centered(p+shifts),p)
    a=2*torch.ones((2,1))
    b=.01*torch.ones_like(a)
    good=torch.cat((2*a,-a+b,-a-b),1)
    wrong=good[:,[0,2,1]]
    cos=torch.nn.functional.cosine_similarity(good,wrong,dim=1)
    assert (cos>.9999).all() and (good.argmin(1)!=wrong.argmin(1)).all()
    assert torch.max(angle(good,wrong)-(good-wrong).square().mean(-1)).abs()<1.e-10
    counter={}
    for j,t in enumerate(forecast.plans(np.zeros(1))):
        step=torch.arange(21.,31.)+1.-8*t[0,:,4]
        add=t[0,:,3]*(step-23)*(step-29)
        if j==2:
            assert (add[:6]==0).all() and (add[6:]==-8).all()
        else:
            assert (add==0).all()
        counter[str(j)]=add.tolist()
    write('evidence/branch_angle_check.json',dict(grad=gradients,example_cos=float(cos[0]),
          same_train_different_17=counter,auxiliary_target_is_fixed=not z.requires_grad))


if __name__=='__main__':
    setup()
    cmd=sys.argv[1]
    if cmd=='smoke':
        smoke()
    elif cmd=='train':
        train(sys.argv[2])
    elif cmd=='budget':
        budget()
    else:
        assert cmd=='blind'
        blind('main',False)
        blind('main',True)
        blind('boundary',False)
