import json
from pathlib import Path
import numpy as np

def verify():
    y=np.load('panel.npz')['y']
    z=np.load('calibration-forecasts.npz')
    stored=json.loads(Path('calibration.json').read_text())
    independent=np.load('two-ingredient-forecast.npz')
    differences=[];ident=[]
    for k in z.files:
        d=z[k]-y
        # Equal weighting of three physical sequencing runs after squaring.
        by=[np.linalg.norm(v.ravel())/np.sqrt(v.size) for v in d]
        differences.append(abs(np.linalg.norm(by)/np.sqrt(len(by))-stored[k]['rmse']))
    for a,b in [('both/direct','direct'),('one/direct','single_component_direct')]:
        ident.append(float(abs(z[a]-independent[b]).max()))
    groups={}
    weights=json.loads(Path('calibration-coefficients.json').read_text())
    for tag in ('pair','one','both'):
        W=np.array([v for k,v in weights.items() if k.startswith(tag+'/')])
        groups[tag]=dict(folds=len(W),kernel_nonzero_global=int(sum(W[:,2]>0)),kernel_nonzero_component=int(sum(W[:,3]>0)))
    return dict(recalculated_model_scores=len(differences),maxabs_rmse=float(max(differences)),independent_direct_reconstruction_maxabs=ident,weights=groups)
if __name__=='__main__':
    Path('calibration-check.json').write_text(json.dumps(verify(),indent=2))

