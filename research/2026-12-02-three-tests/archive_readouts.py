"""Export selected affine readouts, then reload them and reproduce the scored predictions."""
import json
from pathlib import Path
import numpy as np
from codec import fit

ROOT=Path(__file__).resolve().parent


def main():
    params={}
    def save_map(name,x,y,penalty=.12):
        model=fit(x,y,penalty)
        bias=model(np.zeros((1,x.shape[1])))[0]
        params[name+"_bias"]=bias
        params[name+"_weight"]=model(np.eye(x.shape[1]))-bias
    data=np.load(ROOT/"development-panels.npz")
    scores=json.loads((ROOT/"codec.json").read_bytes())
    assert scores["blend_parent"]=="R3" and scores["blend_direct"]=="ridge_change"
    codec_pred=np.load(ROOT/"codec-pred.npz")
    for panel in ("Cuomo","Jerber"):
        x=data[panel+"_x"].astype(float)
        train=data[panel+"_split"]=="train"
        pairs=codec_pred[panel+"_19_pairs"]
        for i,j in pairs:
            save_map(f"{panel}_{i}{j}",x[train,i],x[train,j]-x[train,i])
        for seed in (19,43):
            prefix=f"{panel}_{seed}"
            params[prefix+"_gain"]=scores["results"][prefix]["diagnostics"]["train_residual_gain"]
    clone=np.load(ROOT/"larry.npz")
    x,count,split=(clone[k] for k in ("x","count","split"))
    chosen=json.loads((ROOT/"clones.json").read_bytes())["chosen"]
    for i,j in ((0,1),(0,2),(1,3),(2,4),(0,3),(0,4)):
        train=(split=="train")&(count[:,i]>0)&(count[:,j]>0)
        save_map(f"clone_{i}{j}",x[train,i],x[train,j],
                 chosen["direct"] if i==0 and j>=3 else chosen["open"])
    train=(split=="train")&(count[:,[0,3,4]]>0).all(1)
    save_map("clone_contrast",x[train,0],x[train,3]-x[train,4],chosen["direct_paired_contrast"])
    np.savez_compressed(ROOT/"selected-readouts.npz",**params)
    stored=np.load(ROOT/"selected-readouts.npz")
    def apply(name,v):
        return v@stored[name+"_weight"]+stored[name+"_bias"]
    errors=[]
    def check(x,y):
        errors.append(float(np.max(abs(x-y))))
    for panel in ("Cuomo","Jerber"):
        x=data[panel+"_x"][data[panel+"_split"]=="test"].astype(float)
        pairs=codec_pred[panel+"_19_pairs"]
        direct=np.stack([x[:,i]+apply(f"{panel}_{i}{j}",x[:,i]) for i,j in pairs],1)
        for seed in (19,43):
            head=f"{panel}_{seed}_"
            raw,anchored=(codec_pred[head+k] for k in ("R1","R2"))
            check((raw+(anchored-raw)*stored[head+"gain"]+direct)/2,codec_pred[head+"R10"])
    expected=np.load(ROOT/"clones-pred.npz")
    src=clone["x"][(split=="test")&(count[:,[0,3,4]]>0).all(1),0]
    check(apply("clone_contrast",src),expected["paired_p_direct_paired_contrast"][:,0])
    for k in (1,2):
        check(apply(f"clone_{k}{k+2}",apply(f"clone_0{k}",src)),expected["paired_p_open"][:,k-1])
        check(apply(f"clone_0{k+2}",src),expected["paired_p_direct"][:,k-1])
    assert max(errors)<1e-10
    receipt=dict(parameter_arrays=len(stored.files),complete_forecast_comparisons=len(errors),max_difference=max(errors))
    (ROOT/"selected-readouts.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=="__main__":main()
