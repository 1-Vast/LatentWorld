"""Read the six published GSE87326 FPKM columns and check drug-response transfer between two backgrounds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np


PREFIX = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87326/suppl/"
FILE = "GSE87326_M249DDR5.SKMEL28DDR1.fpkm.Sep2016.xlsx"
LINES = ("M249DDR5", "SKMel28DDR1")
TIMES = ("drug6hr", "nodrug6hr", "nodrug24hr")


def read_table(path):
    # The publisher's single worksheet stores gene labels in the shared-string table.
    with ZipFile(path) as z:
        strings = ["".join(t.text or "" for t in el.findall(".//{*}t"))
                   for el in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("{*}si")]
        rows = []
        with z.open("xl/worksheets/sheet1.xml") as handle:
            for _,row in ET.iterparse(handle, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                cells = {}
                for c in row.findall("{*}c"):
                    v = c.findtext("{*}v")
                    if v is not None and c.get("t")!="e":
                        col = re.match("[A-Z]+", c.get("r")).group()
                        cells[col] = strings[int(v)] if c.get("t")=="s" else float(v)
                rows.append([cells.get(col) for col in "ABCDEFG"])
                row.clear()
    header = rows.pop(0)
    wanted = [l+"-"+t for l in LINES for t in TIMES]
    assert header[0]=="Gene" and set(header[1:])==set(wanted)
    order = [header.index(col) for col in wanted]
    names = [r[0] for r in rows]
    duplicates = {name for name,n in Counter(names).items() if n>1}
    # Single exact symbols only. No alias expansion, transcript mapping, Excel date repair or duplicate averaging.
    keep = [j for j,n in enumerate(names) if isinstance(n,str) and n not in duplicates and
            re.fullmatch(r"[A-Za-z][A-Za-z0-9.-]*",n) and not re.fullmatch(r"ENS[A-Z]*[GTP][0-9]+(?:\.[0-9]+)?",n)]
    counts = np.asarray([[rows[j][i] for i in order] for j in keep],float)
    if np.any(counts[np.isfinite(counts)]<0):
        raise ValueError("Negative FPKM")
    with np.errstate(invalid="ignore"):
        data = np.log2(1+counts).reshape(len(keep),2,3)
    return np.array([names[j] for j in keep]),data,dict(input_rows=len(names),retained_exact_symbols=len(keep),
            ambiguous_or_nonsymbol_rows=len(rows)-len(keep),repeated_labels=len(duplicates),headers=header)


def score(target, donor):
    nt, nd = np.linalg.norm(target), np.linalg.norm(donor)
    return dict(genes=len(target),zero_rmse=float(np.sqrt(np.mean(target**2))),
                transfer_rmse=float(np.sqrt(np.mean((target-donor)**2))),
                cosine=float(target@donor/(nt*nd)) if nt and nd else None)


def main(args):
    genes,data,input_info = read_table(args.xlsx)
    idx = {g:i for i,g in enumerate(genes)}
    out = dict(dataset="GSE87326",source=PREFIX+FILE,sha256=sha256(args.xlsx.read_bytes()).hexdigest(),
               input=input_info,unit="Two resistant backgrounds, one released RNA profile per condition. No RNA at the pre-branch cut and no continued-drug RNA at 24 h.",
               treatment="1 uM vemurafenib plus 1 uM selumetinib. Both withdrawn together. GSM2327801–GSM2327806.",
               scale="log2(1+author Cuffnorm FPKM); no within-test scaling or target-fitted slope.",
               publication="https://doi.org/10.1158/2159-8290.CD-17-0682",
               editorial_notice="https://doi.org/10.1158/2159-8290.CD-24-0612",
               scope="6 h compares observed withdrawal minus continuation. 6→24 h compares two post-withdrawal snapshots on one arm. The other background's observed difference is transferred unchanged. Genes and WM989 folds are not biological replicates.",
               results={})
    saved = dict(genes=genes,log2p1_fpkm=data,backgrounds=np.array(LINES),times=np.array(TIMES))
    for label,a,b in (("withdrawal_minus_continued_6h",1,0),("withdrawal_6_to_24h",2,1)):
        delta = data[:,:,a]-data[:,:,b]
        valid = np.isfinite(delta).all(1)
        if not valid.any():
            raise ValueError("No complete gene rows for "+label)
        d = delta[valid].T
        result = {"all_exact_symbols":{l:score(d[j],d[1-j]) for j,l in enumerate(LINES)}}
        saved[label+"_complete_gene_rows"] = np.flatnonzero(valid)
        saved[label+"_true_delta"] = d
        saved[label+"_other_background_delta"] = d[::-1]
        if args.strict:
            result["wm989_frozen_readout"] = {}
            for k in range(5):
                source = args.strict/"seen"/f"fold_{k}.npz"
                with np.load(source,allow_pickle=False) as f:
                    panel = f["targets"].astype(str)
                    assert len(np.unique(panel))==len(panel)==64
                    present = np.array([i for i,g in enumerate(panel) if g in idx and valid[idx[g]]],int)
                    if not len(present):
                        raise ValueError("Empty intersection with frozen WM989 outcome panel")
                    r = [idx[panel[i]] for i in present]
                    d = delta[r].T
                    view = {l:{"donor_all":score(d[j],d[1-j])} for j,l in enumerate(LINES)}
                    key=f"{label}_fold{k}"
                    saved[key+"_gene_rows"] = np.asarray(r)
                    for name in ("plain","branch"):
                        basis = f[name+"_decoder"][present]
                        u,s,_ = np.linalg.svd(basis,full_matrices=False)
                        rank = sum(s>max(basis.shape)*np.finfo(float).eps*s[0])
                        u = u[:,:rank]
                        predicted = (d[::-1]@u)@u.T
                        saved[key+"_"+name+"_other_background_projected"] = predicted
                        for j,l in enumerate(LINES):
                            view[l][name] = dict(**score(d[j],predicted[j]),rank=int(rank),
                              target_energy_in_span=float(np.sum((d[j]@u)**2)/(d[j]@d[j])) if d[j]@d[j]>0 else None)
                result["wm989_frozen_readout"][str(k)] = view
        out["results"][label] = result
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"readouts.npz",**saved)
    (args.out/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xlsx",type=Path,required=True)
    p.add_argument("--strict",type=Path,help="Optional previously frozen WM989 strict run root with seen/fold_*.npz")
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
