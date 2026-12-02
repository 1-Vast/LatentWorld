"""Join official HTS 2.5 uM log2FC to independently measured RNA."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
RAW=PROJECT/"datatset/PRISM-19Q4"


def parent(smiles):
    # Official annotation stores comma-delimited alternative strings, commonly
    # a valid SMILES followed by a trailing delimiter.
    molecule=next((m for part in str(smiles).split(",") if part.strip()
                   for m in [Chem.MolFromSmiles(part.strip())] if m is not None),None)
    return Chem.MolToInchiKey(rdMolStandardize.ChargeParent(molecule)) if molecule is not None else None


def main():
    table=pd.read_csv(RAW/"primary-screen-replicate-collapsed-treatment-info.csv")
    names={"afatinib":"Afatinib","everolimus":"Everolimus","gemcitabine":"Gemcitabine",
           "jq1-(+)":"JQ1","taselisib":"Taselisib","trametinib":"Trametinib"}
    candidates=table[table["name"].str.lower().isin(names)&(table.screen_id=="HTS")&
                     np.isclose(table.dose,2.5)].copy()
    chemistry={row["drug"]:row for row in json.loads((HERE/"chemistry.json").read_text())}
    mapping=[]
    for row in candidates.to_dict("records"):
        drug=names[row["name"].lower()]
        expected=parent(chemistry[drug]["SMILES"])
        observed=parent(row["smiles"])
        mapping.append(dict(drug=drug,column=row["column_name"],broad_id=row["broad_id"],
                            expected_parent=expected,observed_parent=observed,match=expected==observed))
    accepted=[row for row in mapping if row["match"]]
    info=pd.read_csv(RAW/"primary-screen-cell-line-info.csv")
    idmap=info.set_index("row_name")["depmap_id"].to_dict()
    matrix=pd.read_csv(RAW/"primary-screen-replicate-collapsed-logfold-change.csv",
                       usecols=lambda col:col.startswith("Unnamed") or col in {row["column"] for row in accepted},index_col=0)
    matrix["cell"]=[idmap.get(str(index)) for index in matrix.index]
    matrix=matrix.dropna(subset=["cell"]).groupby("cell").mean()
    profiles=np.load(HERE.parent/"evidence/mixseq-expt10.npz")
    record=[]
    for i,(drug,cell) in enumerate(zip(profiles["drug"],profiles["cell"])):
        columns=[row["column"] for row in accepted if row["drug"]==drug]
        if cell not in matrix.index or not columns:continue
        values=matrix.loc[cell,columns].dropna()
        if len(values):
            record.append((i,float(values.mean())))
    ids=np.array([i for i,_ in record])
    np.savez_compressed(HERE/"functional.npz",source=profiles["source"][ids],rna=profiles["rna"][ids],
        drug=profiles["drug"][ids],cell=profiles["cell"][ids],genes=profiles["genes"],
        log2fc=np.array([value for _,value in record]))
    receipt=dict(n=len(record),drugs=sorted(set(profiles["drug"][ids])),mapping=mapping,
        inputs={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in RAW.glob("*") if path.is_file()},
        label="official primary HTS 2.5 uM replicate-collapsed log2FC, duplicate cell rows and matched batches averaged")
    (HERE/"functional-data.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":main()
