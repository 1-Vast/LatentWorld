"""Poison held outcomes, retain pretreatment inputs, reload frozen model and compare query predictions."""
from pathlib import Path
import numpy as np,json,sys,torch
sys.path.insert(0,str(Path('../system').resolve()))
import world
def run():
    orig=world.S
    torch.set_num_threads(1)
    result=[]
    for fold in range(3):
        folder=Path('../system')/f'{fold}-open';lock=json.load(open(folder/'lock.json')); tr,te=lock['train'],lock['held']
        m=world.System(17,lock['config'])
        w=torch.load(folder/'full-37.pt',weights_only=True)
        for k,mod in [('transition',m.native.transition),('context',m.ctx),('basis',m.basis),('read',m.read)]:mod.load_state_dict(w[k])
        m.drug.data.copy_(w['drug']);m.eval()
        base={k:orig[k] for k in orig.files}
        def compute(data):
            world.S=data
            p=world.xy(tr,lock['config'],'full')
            return world.evaluate(m,p,tr,te,False,True)
        a=compute(base)
        rng=np.random.default_rng(31415+fold); po=dict(base)
        for k in ['utility','obs_panel','zt_full','tt_full']:
            d=base[k].copy();d[te]=rng.normal(0,50,size=d[te].shape);po[k]=d
        b=compute(po)
        result.append({'held':te,'functional_pred_max':float(abs(a['pred']-b['pred']).max()),'rna_trajectory_pred_max':float(abs(a['path']-b['path']).max()),'positive_control_restart_max':float(abs(a['restart']-b['restart']).max())})
        world.S=orig
    assert max(i['functional_pred_max']+i['rna_trajectory_pred_max'] for i in result)==0 and min(i['positive_control_restart_max'] for i in result)>0.001
    Path('visibility.json').write_text(json.dumps(result,indent=2)); print(result)
if __name__=='__main__':run()
