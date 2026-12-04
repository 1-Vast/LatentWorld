"""Test marginalizing native trajectories against single-calendar and single-state plug-ins."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.special import softmax
from experiment import Arm, Predictor
from projected import inputs


def interpolate(center, t):
    a=t.floor().long()
    b=(a+1).clamp_max(len(center)-1)
    return center[a]+(t-a).unsqueeze(1)*(center[b]-center[a])


@torch.no_grad()
def run(name):
    base=Path("projected")/name
    dst=Path("calendar-plugin")/name
    dst.mkdir(parents=True, exist_ok=True)
    x,groups,_,plans=inputs(name)
    reports={};replay=0.;difference=0.
    for f,(train,test,_) in enumerate(plans):
        bundle=np.load(base/f"fold{f}-projected.npz")
        inp=np.load(base/f"fold{f}-input.npz")
        net=Predictor(Arm("native"),torch.as_tensor(inp["train_histories"],dtype=torch.float32))
        net.load_state_dict(torch.load(base/f"fold{f}-native.pt",weights_only=True));net.eval()
        raw=x[test][:,:,inp["genes"]]; n,t,g=raw.shape; k=t-2
        src=torch.tensor(raw[:,:-2].reshape(-1,g)).float()
        h=torch.full((len(src),),24.)
        w=torch.tensor(softmax(bundle["evidence"][0],axis=1),dtype=torch.float64)
        mean=(w@torch.arange(k,dtype=w.dtype)).float()
        center=net.center
        refs=[(w@center[j:j+k].double()).float() for j in range(3)]
        expected_calendar=net.world.initial_state(net.cloud(src-interpolate(center,mean)))
        expected_reference=net.world.initial_state(net.cloud(src-refs[0]))
        starts=[net.start(src,s) for s in range(k)]
        expected_state=dict(starts[0])
        for key in expected_state:
            if key=="z":
                states=torch.stack([v[key] for v in starts],dim=1)
                expected_state[key]=torch.einsum("nk,nkcd->ncd",w,states.double()).float()
            else:
                for v in starts[1:]:
                    if isinstance(v[key],torch.Tensor): assert torch.equal(v[key],expected_state[key])
                    else: assert v[key] is expected_state[key]
        methods={m:[] for m in ("calendar","reference","latent","terminal","hard","uniform","archive")}
        for j in (1,2):
            starts=[net.step(v,h) for v in starts]
            candidates=torch.stack([net.output(v,s+j) for s,v in enumerate(starts)],1).double()
            expected_calendar=net.step(expected_calendar,h)
            expected_reference=net.step(expected_reference,h)
            expected_state=net.step(expected_state,h)
            methods["calendar"].append(interpolate(center,mean+j)+net.decoder(expected_calendar["z"][:,0]))
            methods["reference"].append(refs[j]+net.decoder(expected_reference["z"][:,0]))
            methods["latent"].append(refs[j]+net.decoder(expected_state["z"][:,0]))
            methods["terminal"].append(torch.einsum("nk,nkg->ng",w,candidates))
            methods["hard"].append(candidates[torch.arange(len(src)),w.argmax(1)])
            methods["uniform"].append(candidates.mean(1))
            archive=torch.from_numpy(bundle["candidate_predictions"][:,:,j-1])
            methods["archive"].append(torch.einsum("nk,nkg->ng",w,archive))
            replay=max(replay,(candidates-archive).abs().max().item())
        result={m:torch.stack(values,1).double().numpy() for m,values in methods.items()}
        np.testing.assert_allclose(result["terminal"],result["archive"],rtol=1e-6,atol=1e-6)
        difference=max(difference,np.abs(result["terminal"]-result["archive"]).max())
        y=bundle["truth"];ids=bundle["groups"]
        np.savez_compressed(dst/f"fold{f}.npz",**result,truth=y,groups=ids,posterior=w.numpy())
        for group in np.unique(ids):
            select=ids==group
            assert str(group) not in reports
            reports[str(group)]={m:np.mean(np.sqrt(np.mean((p[select]-y[select])**2,axis=2)),axis=0).tolist() for m,p in result.items()}
    scores={m:np.mean([v[m] for v in reports.values()],axis=0).tolist() for m in methods}
    contrasts={}
    for m in ("calendar","reference","latent","hard","uniform"):
        v=np.array([a["terminal"][1]-a[m][1] for a in reports.values()])
        boots=np.random.default_rng(12044).choice(v,(50000,len(v))).mean(1)
        contrasts[m]=dict(delta=v.mean(),ci=np.quantile(boots,[.025,.975]).tolist(),wins=int((v < -1.e-5).sum()),losses=int((v > 1.e-5).sum()))
    return dict(n=len(reports), scores=scores,per_group=reports,contrasts=contrasts,candidate_replay_max=replay,
                terminal_archive_max=difference)


if __name__=="__main__":
    out={s:run(s) for s in ("strober","rat","tcell","tcell4","sleep","cuomo","late")}
    Path("calendar-plugin.json").write_text(json.dumps(out,indent=2))
