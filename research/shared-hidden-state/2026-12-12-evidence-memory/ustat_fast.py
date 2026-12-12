"""Exact two-edge contraction for ustat_state.State. See analysis/fast-contract.md.

step1 and step2 return unnormalized tensors. The cut suffices for one more
root prediction. Use the full state operator for any longer continuation.
"""
from functools import lru_cache
from time import perf_counter
from typing import NamedTuple

import torch


class Cut(NamedTuple):
    u1: torch.Tensor
    u2: torch.Tensor


@lru_cache(maxsize=16)
def _layout(device,dtype,pair):
    # A row per unary label, then a row per ordered pair. The ten underlying
    # categorical rows are in the same upper-triangular order as ustat_state.
    with torch.inference_mode(False):
        index = torch.tensor([0,4,7,9, 0,1,2,3, 1,4,5,6, 2,5,7,8, 3,6,8,9],device=device)
        scale = torch.tensor([1.-pair]*4+[pair]*16,device=device,dtype=dtype)
    return index,scale[:,None]


def _kernel(logits,pair):
    if logits.ndim!=3 or logits.shape[1:]!=(10,4):
        raise ValueError('expected logits [B,10,4]')
    if not isinstance(pair,(float,int)) or not 0.<=pair<=1.:
        raise ValueError('pair must be a fixed probability')
    index,scale = _layout(logits.device,logits.dtype,pair)
    return logits.softmax(-1).index_select(1,index)*scale


def pack(start):
    """Pack four observed moments as [B,21,20]. Cache only for fixed sources."""
    u,v,w,t = start
    n = u.shape[0]
    mixed = w.reshape(n,16,4)
    left = torch.cat((u[:,None],v,mixed),1)
    right = torch.cat((v.reshape(n,1,16),mixed.transpose(1,2),t.reshape(n,16,16)),1)
    return torch.cat((left,right),2)


def step1(start,first,pair=.25):
    """Read a State or pack(start) and return Cut(u1,u2) for a delayed suffix."""
    block = start if isinstance(start,torch.Tensor) else pack(start)
    if block.shape!=(first.shape[0],21,20):
        raise ValueError('expected a packed state [B,21,20] or initial State')
    k = _kernel(first,pair)
    y = torch.bmm(block,k)
    return Cut(y[:,0],torch.bmm(k.transpose(1,2),y[:,1:]))


def step2(state,second,pair=.25,detach=False):
    """Root [B,4] from a Cut, State or pack(start). Detach only the incoming state."""
    if isinstance(state,torch.Tensor):
        x = state[:,:1]
    else:
        x = torch.cat((state.u1,state.u2.flatten(1)),1)[:,None]
    if detach:
        x = x.detach()
    return torch.bmm(x,_kernel(second,pair))[:,0]


def rollout(start,first,second,pair=.25,direct=False,detach=False):
    """Return a supervised cut and terminal root, [B,4]. Direct resets to start.

    The caller supplies the second schedule-conditioned logits for a direct fit.
    detach cuts the terminal loss path into the predicted middle only.
    """
    cut = step1(start,first,pair)
    end = step2(start if direct else cut,second,pair,detach=detach and not direct)
    return cut,end


def _reference(start,first,second,pair,direct,detach):
    from ustat_state import State,step
    cut = step(start,first,pair)
    source = start if direct else cut
    if detach and not direct:
        source = State(*(u.detach() for u in source))
    return Cut(cut.u1,cut.u2),step(source,second,pair).u1


def _fixture(device,dtype,batch):
    from ustat_state import initial
    generator = torch.Generator(device=device).manual_seed(1943)
    def random(*shape):
        return torch.randn(batch,*shape,dtype=dtype,device=device,generator=generator)
    prob = random(10,4).softmax(-1)
    valid = torch.arange(10,device=device)[None,:] < 4+torch.arange(batch,device=device)[:,None]%7
    return initial(prob,valid),random(10,4).requires_grad_(),random(10,4).requires_grad_()


def _objective(cut,y):
    return cut.u1.square().sum()+cut.u2.square().sum()+y.square().sum()


@torch.enable_grad()
def check(device='cpu'):
    """Compare the cut, root and all input derivatives to the full implementation."""
    from ustat_state import State,bernstein,compose
    device = torch.device(device)
    result = dict(device=str(device),torch=str(torch.__version__))
    for dtype,tol in ((torch.float64,1.e-11),(torch.float32,5.e-6)):
        start,f,g = _fixture(device,dtype,7)
        start = State(*(u.detach().requires_grad_() for u in start))
        inputs = (*start,f,g)
        # An asymmetric VJP also tests the order of the two free output slots.
        probes = [torch.arange(u.numel(),device=device,dtype=dtype).reshape_as(u).cos()
                  for u in (start.u1,start.u2,start.u1)]
        errors = {'value':[],'gradient':[],'probability':[]}
        def compare(x,y,kind='value'):
            torch.testing.assert_close(x,y,atol=tol,rtol=tol)
            errors[kind].append(float((x-y).abs().max()))
        def derivatives(output):
            mid,y = output
            loss = sum((u*v).sum() for u,v in zip((*mid,y),probes))
            return torch.autograd.grad(loss,inputs,retain_graph=True)
        for pair in (0.,.25,.61,1.):
            for direct,detach in ((False,False),(True,False),(False,True)):
                ref = _reference(start,f,g,pair,direct,detach)
                expected = derivatives(ref)
                for source in (start,pack(start)):
                    cut,y = rollout(source,f,g,pair,direct,detach)
                    for new,old in zip((*cut,y),(*ref[0],ref[1])):
                        compare(new,old)
                        assert (new>=0.).all()
                        total = new.flatten(1).sum(1)
                        compare(total,torch.ones_like(total),'probability')
                    for new,old in zip(derivatives((cut,y)),expected):
                        compare(new,old,'gradient')
                    a,b = torch.autograd.grad((y*probes[-1]).sum(),(f,g),allow_unused=True)
                    if direct or detach:
                        assert a is None
                    else:
                        assert a.abs().max()>1.e-9
                    assert b.abs().max()>1.e-9
                if not direct:
                    compare(y,bernstein(start,compose(f,g,pair),probs=True))
        result[str(dtype)] = {k:dict(count=len(v),max_abs=max(v)) for k,v in errors.items()}
    return result


def benchmark(device='cpu',dtype=torch.float32,batch=512,repeats=20):
    """Mean wall milliseconds per call after warm-up. Measures fixed-source training."""
    device = torch.device(device)
    if batch<1 or repeats<1 or dtype not in (torch.float32,torch.float64):
        raise ValueError('positive batch/repeats and float32 or float64 required')
    start,f,g = _fixture(device,dtype,batch)
    cached = pack(start)
    def sync():
        if device.type=='cuda':
            torch.cuda.synchronize(device)
    def measure(fn):
        for _ in range(3):
            fn()
        sync()
        then = perf_counter()
        for _ in range(repeats):
            fn()
        sync()
        return 1000*(perf_counter()-then)/repeats
    result = dict(device=str(device),dtype=str(dtype),torch=str(torch.__version__),
                  threads=torch.get_num_threads(),batch=batch,repeats=repeats,
                  pack_ms=measure(lambda:pack(start)))
    if device.type=='cuda':
        result.update(gpu=torch.cuda.get_device_name(device),tf32=torch.backends.cuda.matmul.allow_tf32)
    for direct in (False,True):
        timing = {}
        for name,fn,source in (('full',_reference,start),('raw',rollout,start),('packed',rollout,cached)):
            def run():
                cut,y = fn(source,f,g,.25,direct,False)
                if torch.is_grad_enabled():
                    torch.autograd.grad(_objective(cut,y),(f,g))
            with torch.no_grad():
                forward = measure(run)
            with torch.enable_grad():
                train = measure(run)
            timing[name] = dict(forward_ms=forward,forward_backward_ms=train)
        result['direct' if direct else 'rollout'] = timing
    return result
