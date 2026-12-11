"""Every drug-pair contrast on the two separately plated Busch screens, before selection."""
import itertools
import json
import hashlib
from pathlib import Path
from audit import np, pd, read, PAN, BUS

def main():
    follow=read(BUS/"follow.rds")
    first=read(PAN)
    follow=follow.loc[(abs(follow.Dose.astype(float)-.1)<=.001) & (follow.Treatment=="Vemurafenib") & (follow.CellLine!="Parental")]
    acts=sorted(follow.Name.unique())
    first=first.loc[(abs(first.Dose.astype(float)-.1)<=1e-6) & (first.Treatment=="Vemurafenib") & first.Name.isin(acts)]
    clone=sorted(set(first.CellLine) & set(follow.CellLine))
    x=first.loc[first.CellLine.isin(clone)].pivot(index="CellLine",columns="Name",values="Toxicity").loc[clone,acts]
    h=follow.pivot(index=["CellLine","Replicate"],columns="Name",values="Toxicity")
    vals=np.stack([x.to_numpy(),h.xs("1",level="Replicate").loc[clone,acts],h.xs("2",level="Replicate").loc[clone,acts]],2)
    assert vals.shape==(4,20,3) and np.isfinite(vals).all()
    ids=list(itertools.combinations(range(4),2))
    records=[]; cube_raw=[]; fixed={}
    for i,j in itertools.combinations(range(20),2):
        delta=vals[:,i,:]-vals[:,j,:]
        for k in range(4):
            cube_raw.append([clone[k],acts[i],acts[j],*delta[k].tolist()])
        example=[]
        for g,h in ids:
            signs=np.sign(delta[[g,h],:])
            discover=bool(signs[0,0]*signs[1,0]<0)
            confirmed=bool(discover and (signs==signs[:,:1]).all())
            if confirmed: example.append([clone[g],clone[h]])
            records.append([acts[i],acts[j],clone[g],clone[h],discover,confirmed,*delta[g].tolist(),*delta[h].tolist()])
        if example:fixed[f"{acts[i]} | {acts[j]}"]=example
    assert len(records)==1140
    pd.DataFrame(records,columns=["action_A","action_B","clone_x","clone_y","opposite_first","opposite_in_same_directions_all_screens","x_screen","x_follow_1","x_follow_2","y_screen","y_follow_1","y_follow_2"]).to_csv("all_190_x_6.csv",index=False)
    pd.DataFrame(cube_raw,columns=["clone","action_A","action_B","AminusB_first","AminusB_follow_1","AminusB_follow_2"]).to_csv("all_190_x_4.csv",index=False)
    oldte=[]
    allf=read(BUS/"follow.rds")
    for g,n in [("Vemurafenib",3),("DabTram",2)]:
        names=set(allf.loc[(allf.Treatment==g)&(allf.CellLine!="Parental"),"CellLine"])
        oldte+=sorted(names,key=lambda k:hashlib.sha256(("midpoint100|"+k).encode()).digest())[:n]
    assert len(oldte)==5
    print("historical test",oldte)
    summary=dict(historical_test=oldte,match=clone,first_assay_assignments={k:int(first.loc[first.CellLine==k,"Screen"].iloc[0]) for k in clone},
         overdose_tolerance_follow_uM=.001,first_uM=.1,
         technical_confirmed_unique_pairs=len(fixed),legal_menu_pairs=190,
         confirmed_coordinates=fixed,filename_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ["all_190_x_4.csv","all_190_x_6.csv"]})
    Path("busch_190_replicated.json").write_text(json.dumps(summary,indent=2))
if __name__=="__main__":main()

