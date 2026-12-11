"""The author's four in-line controls in both screens, preserving the fixed two-drug question."""
from audit import np, pd, PAN, BUS, read, track, audit, Path, json, sources

def run():
    validation=read(BUS/"controls.rds")
    first=read(PAN)
    clone=["C12","D13","D4","E2"]
    names=sorted(validation.Drug.unique())
    assert len(names)==4
    v=validation[(validation.Dose==.1) & (validation.Treatment=="Vemurafenib") & validation.CellLine.isin(clone)]
    d=first[(first.Dose==.1) & (first.Treatment=="Vemurafenib") & first.CellLine.isin(clone) & first.Name.isin(names)]
    data={}
    diffs={}
    for c in clone:
        z=d[d.CellLine==c].set_index("Name").loc[names].Toxicity
        a=v[v.CellLine==c].set_index("Drug").loc[names]
        vals=np.stack([z,a.Toxicity_Rep1,a.Toxicity_Rep2])
        assert np.isfinite(vals).all() and vals.shape==(3,4)
        data[c]=vals
        diffs[c]=dict(first_screen=int(d[d.CellLine==c].Screen.iloc[0]),
                      clofarabine_minus_dasatinib=(vals[:,names.index("Clofarabine")]-vals[:,names.index("Dasatinib")]).tolist())
    out=dict(fixed_comparison=diffs,all_four_controls=audit({"Vemurafenib":data},names,[("Clofarabine","Dasatinib")]),actions=names,sha256=sources)
    Path("busch_inline.json").write_text(json.dumps(out,indent=2))
    print(diffs)
if __name__=="__main__":run()

