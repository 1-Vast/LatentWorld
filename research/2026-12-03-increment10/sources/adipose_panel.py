"""Create fully replicated human adipogenic study panels from measured assay channels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests

GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz"

def acquire(path, source):
    if not path.exists():
        response = requests.get(source,timeout=75)
        response.raise_for_status()
        path.write_bytes(response.content)
    return dict(file=path.name,url=source,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def raw_channel(file):
    with gzip.open(file,"rt",encoding="latin-1") as stream:
        skip=next(i for i,line in enumerate(stream) if line.startswith('"Block"'))
    color="532" if file.name.endswith("Cy5-reference.gpr.gz") else "635"
    assert file.name.endswith(("Cy5-reference.gpr.gz","Cy3-reference.gpr.gz"))
    col=f"F{color} Median - B{color}"
    table=pd.read_csv(file,sep="\t",encoding="latin-1",skiprows=skip,usecols=["ID","Flags",col])
    table=table[table.ID.fillna("").str.startswith("NM_")].copy()
    # Each physical spot has a measured intensity. Nonpositive values are below background.
    # The prespecified sensitivity run also censors manually flagged spots at background.
    def levels(censor):
        value=table[col].clip(lower=0)
        if censor:value=value.mask(table.Flags < 0,0.)
        return np.log2(1+value).groupby(table.ID).median()
    return levels(False),levels(True),int((table.Flags<0).sum()),len(table)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","previous","out","receipt"):
        ap.add_argument("--"+key,type=Path,required=True)
    a=ap.parse_args();a.cache.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    receipts=[acquire(a.cache/"hg38.refGene.txt.gz",UCSC)]
    table=pd.read_csv(a.cache/"hg38.refGene.txt.gz",sep="\t",header=None,usecols=[1,12],dtype=str)
    pairs=table.drop_duplicates().dropna()
    ref=pairs[~pairs[1].duplicated(False)].set_index(1)[12]
    with np.load(a.previous,allow_pickle=False) as old:
        source_ids=old["ids"]; keep=source_ids!="GSE20697"
        native=old["rep_native"][keep]; old_genes=old["genes"];ids=source_ids[keep].tolist()
    profiles={False:[],True:[]};samples=[]
    for i in range(722178,722184):
        gsm=f"GSM{i}"
        meta=a.cache/(gsm+".soft")
        receipts.append(acquire(meta,GEO+f"?acc={gsm}&targ=self&form=text&view=full"))
        text=meta.read_text(encoding="utf-8").replace("\r","")
        day,br=map(int,re.search(r"!Sample_title = day ([012]) adipogenic diff\. \(mRNA\) BR([12])",text).groups())
        links=re.findall(r"!Sample_supplementary_file = (\S+\.gpr\.gz)",text)
        assert len(links)==2
        scans=[]
        for url in sorted(links):
            file=a.cache/url.split("/")[-1]
            receipts.append(acquire(file,url.replace("ftp://","https://")))
            scans.append(raw_channel(file))
        for censor in (False,True):
            # Before combining scanner channels, rank within each slide using the same 217 labeled probes.
            m=pd.concat([q[int(censor)].rank(pct=True) for q in scans],axis=1)
            assert m.notna().all().all() and len(m)==217
            values=m.mean(1).groupby(m.index.map(ref)).median()
            profiles[censor].append(values)
        samples.append(dict(gsm=gsm,hours=24*day,biological_repeat=br,
            excluded_as_independent_repeats="paired dye swaps",flagged_and_total_spots=[q[2:] for q in scans]))
    assert [(x["hours"],x["biological_repeat"]) for x in samples]==[(t,b) for t in (0,24,48) for b in (1,2)]
    outputs={}
    def save(name,rep,labels,genes):
        good=np.isfinite(rep[:,:,:,0])
        for i,t,k in zip(*np.where(good)):
            v=rep[i,t,k]
            assert np.all(np.isfinite(v))
            rep[i,t,k]=(pd.Series(v).rank(method="average").values-1)/(len(v)-1)
        file=a.out/(name+".npz")
        np.savez_compressed(file,rep=rep,x=np.nanmean(rep,axis=2),ids=np.asarray(labels),groups=np.asarray(labels),
                            genes=np.asarray(genes,dtype=str),times=np.asarray([0,24,48]))
        outputs[name]=dict(shape=list(rep.shape),ids=labels,gene_universe=len(genes),
                           repeats=good.sum(2).tolist(),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    save("adipose_wide",native.copy(),ids,old_genes)
    for censor in (False,True):
        m=pd.concat(profiles[censor],axis=1)
        g,index,_=np.intersect1d(old_genes,m.index,return_indices=True)
        extra=np.full((1,3,native.shape[2],len(g)),np.nan,dtype=np.float32)
        extra[0,:,:2]=m.loc[g].values.T.reshape(3,2,-1)
        save("adipose_censored" if censor else "adipose",np.concatenate([native[:,:,:,index],extra]),ids+["GSE29182"],g)
    record=dict(study="GSE29182",gse_matrix="raw physical sample channels; reference dyes excluded",
                samples=samples,inputs=receipts,prior_panel_sha256=hashlib.sha256(a.previous.read_bytes()).hexdigest(),outputs=outputs)
    a.receipt.write_text(json.dumps(record,indent=2)+"\n")
    print(outputs)
if __name__=="__main__":
    main()
