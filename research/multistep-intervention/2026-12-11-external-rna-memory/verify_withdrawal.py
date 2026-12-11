"""Independently rescore the six original GSE87326 FPKM columns against the archived results."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


WORKBOOK_SHA = "79559aa43406f2794a26d3e63ebe1a2c68572649137cee7444158206eab943c5"
BACKGROUNDS = ("M249DDR5","SKMel28DDR1")
HEADER = ["Gene"]+[name+"-"+cond for name in BACKGROUNDS for cond in ("drug6hr","nodrug24hr","nodrug6hr")]


def original_table(path):
    # Read the fixed GEO sheet by Excel cell coordinates. Keep strings distinct from numbers/dates.
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as z:
        strings=["".join(s.itertext()) for s in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet=ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    assert sheet.find(ns+"dimension").get("ref")=="A1:G25269"
    data=np.full((25268,6),np.nan)
    labels=[None]*len(data)
    headers=[None]*7
    for c in sheet.iter(ns+"c"):
        ref=c.get("r")
        ci,ri=ord(ref[0])-ord("A"),int(ref[1:])-1
        v=c.findtext(ns+"v")
        if v is None or c.get("t")=="e":
            continue
        t=strings[int(v)] if c.get("t")=="s" else float(v)
        if ri==0:
            headers[ci]=t
        elif ci==0:
            labels[ri-1]=t
        else:
            data[ri-1,ci-1]=float(t)
    assert headers==HEADER
    freq=Counter(labels)
    accepted,excluded=[],Counter()
    for j,label in enumerate(labels):
        if freq[label]>1:
            excluded["repeated exact label"]+=1
        elif not isinstance(label,str):
            excluded["numeric or blank gene cell"]+=1
        elif not re.fullmatch("[A-Za-z][a-zA-Z.0-9-]*",label):
            excluded["not one literal symbol token"]+=1
        elif re.fullmatch(r"ENS[A-Z]*[GPT]\d+(?:\.\d+)?",label):
            excluded["Ensembl identifier"]+=1
        else:
            accepted.append(j)
    names=np.asarray([labels[j] for j in accepted])
    assert len(set(names))==len(names) and not np.any(data[np.isfinite(data)]<0)
    # For each background, the author table's physical order is on6, off24, off6.
    log=np.log1p(data[accepted])/np.log(2.)
    return names,log,dict(input_rows=len(labels),retained_exact_symbols=len(names),
        ambiguous_or_nonsymbol_rows=sum(excluded.values()),repeated_labels=sum(n>1 for n in freq.values()),
        headers=headers),dict(excluded)


def score(y,pred):
    a,b,ab=np.mean(y*y),np.mean(pred*pred),np.mean(y*pred)
    return dict(genes=len(y),zero_rmse=float(np.sqrt(a)),transfer_rmse=float(np.sqrt(np.mean((y-pred)**2))),
                cosine=float(ab/np.sqrt(a*b)) if a*b>0 else None)


def main(args):
    summary=json.loads((args.run/"summary.json").read_text())
    assert sha256(args.xlsx.read_bytes()).hexdigest()==WORKBOOK_SHA==summary["sha256"]
    assert summary["dataset"]=="GSE87326" and summary["editorial_notice"].endswith("CD-24-0612")
    names,log,info,excluded=original_table(args.xlsx)
    assert info==summary["input"]
    lookup={v:k for k,v in enumerate(names)}
    differences=[]
    def match(target,want):
        assert set(target)==set(want)
        for k,v in want.items():
            if v is None:
                assert target[k] is None
            else:
                np.testing.assert_allclose(target[k],v,rtol=1e-10,atol=1e-11)
                differences.append(abs(v-target[k]))
    saved=set()
    def replay(n,key,expected):
        if expected.dtype.kind in "f":
            np.testing.assert_allclose(n[key],expected,rtol=1e-10,atol=1e-11,equal_nan=True)
        else:
            np.testing.assert_array_equal(n[key],expected)
        saved.add(key)
    pairs={"withdrawal_minus_continued_6h":((2,0),(5,3)),"withdrawal_6_to_24h":((1,2),(4,5))}
    assert set(summary["results"])==set(pairs)
    sources=[args.strict/"seen"/f"fold_{k}.npz" for k in range(5)]
    with np.load(args.run/"readouts.npz",allow_pickle=False) as n:
        replay(n,"genes",names)
        replay(n,"log2p1_fpkm",log[:,[0,2,1,3,5,4]].reshape(len(names),2,3))
        replay(n,"backgrounds",np.array(BACKGROUNDS))
        replay(n,"times",np.array(["drug6hr","nodrug6hr","nodrug24hr"]))
        for tag,indices in pairs.items():
            contrast=np.asarray([log[:,a]-log[:,b] for a,b in indices])
            good=np.isfinite(contrast).all(0)
            y=contrast[:,good]
            res=summary["results"][tag]
            assert set(res)=={"all_exact_symbols","wm989_frozen_readout"}
            assert set(res["all_exact_symbols"])==set(BACKGROUNDS)
            for j,bg in enumerate(BACKGROUNDS):
                match(res["all_exact_symbols"][bg],score(y[j],y[1-j]))
            for suffix,vals in (("complete_gene_rows",np.flatnonzero(good)),("true_delta",y),("other_background_delta",y[::-1])):
                replay(n,tag+"_"+suffix,vals)
            assert set(res["wm989_frozen_readout"])==set(map(str,range(5)))
            for k,file in enumerate(sources):
                key=f"{tag}_fold{k}"
                panel=res["wm989_frozen_readout"][str(k)]
                assert set(panel)==set(BACKGROUNDS)
                with np.load(file,allow_pickle=False) as f:
                    gene=f["targets"].astype(str)
                    assert len(set(gene))==len(gene)==64
                    keep=np.array([i for i,s in enumerate(gene) if s in lookup and good[lookup[s]]],int)
                    r=np.array([lookup[s] for s in gene[keep]])
                    replay(n,key+"_gene_rows",r)
                    d=contrast[:,r].T
                    for j,bg in enumerate(BACKGROUNDS):
                        assert set(panel[bg])=={"donor_all","plain","branch"}
                        match(panel[bg]["donor_all"],score(d[:,j],d[:,1-j]))
                    for name in ("plain","branch"):
                        D=f[name+"_decoder"][keep]
                        # Solve independently by least squares on the restricted frozen decoder.
                        coefficients,_,rank,_=np.linalg.lstsq(D,d,rcond=None)
                        fitted=D@coefficients
                        np.testing.assert_allclose(D.T@(d-fitted),0.,atol=1e-10)
                        replay(n,key+"_"+name+"_other_background_projected",fitted[:,::-1].T)
                        for j,bg in enumerate(BACKGROUNDS):
                            energy=np.sum(d[:,j]**2)
                            frac=1-np.sum((d[:,j]-fitted[:,j])**2)/energy if energy else None
                            match(panel[bg][name],dict(**score(d[:,j],fitted[:,1-j]),rank=int(rank),target_energy_in_span=frac))
        assert saved==set(n.files)
    result=dict(verified=True,workbook_sha256=WORKBOOK_SHA,strict_fold_sha256=[sha256(p.read_bytes()).hexdigest() for p in sources],
                checked_arrays=len(saved),checked_summary_numbers=len(differences),max_abs_metric_difference=float(max(differences)),
                exact_symbol_exclusion_counts=excluded,source_positions_checked=list(range(1,7)),
                scope="Recomputed the two signed group-level differences, transfer metrics and restricted RNA subspaces. The six released profiles do not identify parent cultures or between-culture variance.",
                editorial_notice="The journal issued a 2024 Expression of Concern on clonogenic growth figure assembly.")
    (args.run/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("xlsx","strict","run"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
