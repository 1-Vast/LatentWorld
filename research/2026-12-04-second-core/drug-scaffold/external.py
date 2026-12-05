"""Train only on PRISM other scaffolds, select unseen candidates in GDSC without fitting any GDSC efficacy."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from gdsc import load_data,score
from panel import BASE
from screen import Screen,random_menu

def main():
    gd=load_data();d=dict(np.load("screen.npz"));a=np.load(BASE/"panel.npz");l=a["labels"]
    info=pd.read_csv("cells.tsv",sep="\t")
    common=sorted(set(d["drug"])&set(gd["chem"]));blocked=set(d["scaffold"][np.isin(d["drug"],common)])
    train=np.flatnonzero(~np.isin(d["scaffold"],list(blocked)))
    raw={}
    for c in ("A549","K562","MCF7"):
        for k in np.unique(d["drug"]):
            ix=(l[:,0]==c)&(l[:,3].astype(float)==24)&(l[:,5].astype(float)==1000)&(a["drug"]==k)
            if ix.any():
                rep=l[ix,1];e=a["target"][ix]-a["source"][ix];raw[c,k]=np.mean([e[rep==s].mean(0) for s in np.unique(rep)],0)
    main={};archive={};choices={}
    for c in ("A549","K562","MCF7"):
        label=info[info.CCLE_ID.str.startswith(c+"_")].depMapID
        assert len(label)==1
        idx=np.flatnonzero(gd["ids"]==label.iloc[0]);assert len(idx)==1
        entries=[(k,gd["y"][idx[0],np.flatnonzero(gd["chem"]==k)[0]]) for k in common if (c,k) in raw]
        gold={k:float(v) for k,v in entries if np.isfinite(v)}
        if len(gold)<3:continue
        rx=(l[:,0]==c)&(l[:,3].astype(float)==24);ctrl=np.unique(a["source"][rx],axis=0).mean(0)
        # Append prospective calls, carrying no GDSC labels in the training/evaluation object.
        qq=np.array([np.flatnonzero(d["drug"]==k)[0] for k in gold])
        phase={k:np.concatenate([v,v[qq]],axis=0) for k,v in d.items()}
        te=np.arange(len(d["y"]),len(phase["y"]));phase["cell"][te]=c;phase["y"][te]=np.nan
        phase["rna0"][te]=ctrl;phase["delta"][te]=np.stack([raw[c,k] for k in gold])
        p=Screen(phase);y=np.array(list(gold.values()));groups={};choices[c]={}
        for mode,model,dd in (("structure","strong direct",phase),("predicted target RNA","predicted RNA",phase),
                              ("observed target RNA","observed RNA",phase),
                              ("reference K562 RNA","observed RNA",dict(phase,delta=np.stack([raw["K562",k] for k in phase["drug"]])))):
            obj=Screen(dd);params=obj.choose(train,model,c)
            val=obj.predictions(train,te,model,*params);groups[mode]=score(y,val);choices[c][mode]=params
            archive[c+"/"+mode]=val
        u=random_menu(y)
        groups["uniform random"]=u[[0,1,3]].tolist()
        for name,expr in (("target RNA magnitude",phase["delta"][te]),("K562 RNA magnitude",np.stack([raw["K562",k] for k in gold]))):
            val=-np.mean(expr**2,axis=1);groups[name]=score(y,val);archive[c+"/"+name]=val
        archive[c+"/keys"]=np.array(list(gold));archive[c+"/gold"]=y
        main[c]=dict(number_of_eligible_candidates=len(gold),scores=groups)
    np.savez_compressed("external-predictions.npz",**archive)
    out=dict(train_only_prism=int(len(train)),excluded_scaffolds=len(blocked),strict_chemical_overlap=len(common),cells=main,inner=choices)
    Path("external-results.json").write_text(json.dumps(out,indent=2));print(main)

if __name__=="__main__":main()
