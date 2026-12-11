"""Score frozen particle predictions against original unpadded endpoint RNA and unseen projections."""
from pathlib import Path
import json,sys
import numpy as np
from study import macro
def main(archive,external,out):
    with np.load(out/'predictions.npz') as generated, np.load(out/'axes.npz') as axis:
        panel=axis['genes']
        with np.load(archive) as a, np.load(external) as e:
            horizons={};directions=np.random.default_rng(77428).normal(size=(32,48))
            directions/=np.linalg.norm(directions,axis=0)
            x=[v[m][:,panel] for v,m in zip(a['target_x'],a['target_valid'])]
            x.extend(v[m][:,panel] for v,m in zip(e['target_x'],e['target_valid']))
            delta_max=0.;summary=json.loads((out/'summary.json').read_text())
            n=0
            for arm,per in summary['metrics'].items():
                for query,modes in per.items():
                    ids=generated[query+'/indices'];group=generated[query+'/groups']
                    truth=np.stack([np.quantile(x[i],[.1,.3,.5,.7,.9],axis=0).T.flatten() for i in ids[:,-1]])
                    joint=np.stack([np.quantile(x[i]@directions,[.1,.3,.5,.7,.9],axis=0).T.flatten() for i in ids[:,-1]])
                    np.testing.assert_allclose(truth,generated[query+'/truth'])
                    for mode,v in modes.items():
                        key=arm+'/'+query+'/'+mode;p=generated[key]
                        q=np.quantile(p,[.1,.3,.5,.7,.9],axis=1).transpose(1,2,0).reshape(len(p),-1)
                        err,by=macro(np.sqrt(np.mean((q-truth)**2,1)),group)
                        delta_max=max(delta_max,abs(err-v['mean']));n+=1
                        pj=np.quantile(p@directions,[.1,.3,.5,.7,.9],axis=1).transpose(1,2,0).reshape(len(p),-1)
                        proj,sub=macro(np.sqrt(np.mean((pj-joint)**2,1)),group)
                        horizons[key]={'new48':proj,'groups':sub,'negative_fraction':float((p<0).mean()),'windows':len(p)}
            assert delta_max<1e-7
            report={'scores_verified':n,'maximum_difference':delta_max,'projections':horizons}
            (out/'audit.json').write_text(json.dumps(report,indent=2))
            print(n,delta_max)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
