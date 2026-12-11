"""Load all 12 factorial E-MTAB-9923 A549 libraries using NCBI's run-level gene counts."""
import argparse
from collections import Counter
from hashlib import md5,sha256
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd


SDRF="https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/923/E-MTAB-9923/Files/E-MTAB-9923.sdrf.txt"
SDRF_SHA="cf7d41065c4f7ab2626014ffccfd57b08850360d1d262b605e03fa52e7175df6"
GENE_INFO="https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
S3="https://sra-rnaseq-analysis.s3.amazonaws.com"
# Entries from the NCBI run index, sorted consecutively from ERR5000295 to ERR5000306.
ANALYSES=[
    ("SRZ912933","494440cf3e83e951646c404e1ceb6d8d"),("SRZ915037","ad492462382d8abf6cc28493e7cf62a7"),
    ("SRZ916823","508e525b320f38c06154e13a8ee560f3"),("SRZ920889","1accde1ba9dd208e53b5d9e4216a98c5"),
    ("SRZ912656","d1cc203d0d1f5e024c69fb11c6d5fd6f"),("SRZ915659","7a37478effd7818f78d8d5098bd39860"),
    ("SRZ919179","c9ba3fcd17979e944b6ad9aa61a364d9"),("SRZ912666","9b54e2638a7f66f90fb2bfa4dc39cbcc"),
    ("SRZ913303","f473d2e1c375f676b37519b8d1940088"),("SRZ912891","6edbcaaf36968928e08d8d202a3db051"),
    ("SRZ912481","1ef88ac3db8fa6274b0f52d9610b92f0"),("SRZ920897","df4af5f4333ce96dd02b08223bff3dc9")]


def source(root,url,hash_fn=sha256,expected=None):
    path=root/url.rsplit("/",1)[1]
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(url,timeout=60) as response:
                    blob=response.read()
                if expected and hash_fn(blob).hexdigest()!=expected:
                    raise ValueError("Downloaded checksum mismatch: "+url)
                tmp=path.with_suffix(path.suffix+".partial");tmp.write_bytes(blob);tmp.replace(path)
                break
            except (URLError,TimeoutError,ValueError):
                if attempt==2:
                    raise
    if expected and hash_fn(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f"Cached checksum mismatch: {path}")
    return path


def main(args):
    args.raw.mkdir(parents=True,exist_ok=True)
    sdrf=source(args.raw,SDRF,sha256,SDRF_SHA)
    design=pd.read_csv(sdrf,sep="\t",dtype=str,keep_default_na=False)
    assert len(design)==24 and design["Comment[ENA_RUN]"].nunique()==12
    assert set(design["Characteristics[cell line]"])=={"A549"}
    records=[];counts=[];order=None
    for j,(srz,checksum) in enumerate(ANALYSES):
        run=f"ERR{5000295+j}"
        group=design[design["Comment[ENA_RUN]"]==run]
        assert len(group)==2 and group["Comment[FASTQ_URI]"].nunique()==2
        row=group.iloc[0]
        fields=("Source Name","Comment[ENA_SAMPLE]","Comment[ENA_EXPERIMENT]","Factor Value[stimulus]")
        assert all(group[k].nunique()==1 for k in fields)
        sample,biol,experiment,treatment=[row[k] for k in fields]
        a,b=treatment.split("+washout+")
        assert {a,b}<={"dexamethasone","ethanol"}
        h,s=int(a=="dexamethasone"),int(b=="dexamethasone")
        rep=j%3+1
        assert sample=="RNA-seq_"+("dex" if h else "etoh")+"_"+("dex" if s else "etoh")+f"_rep{rep}"
        assert (h,s)==((1,1),(1,0),(0,1),(0,0))[j//3]
        assert biol==f"ERS{5472843+j}" and experiment==f"ERX{4809581+j}"
        url=f"{S3}/tsv/{srz}/{run}.ncbi-gene-counts.tsv"
        f=source(args.raw,url,md5,checksum)
        table=pd.read_csv(f,sep="\t",dtype={"Geneid":str})
        assert list(table.columns)==["Geneid",run+"_count"] and table.Geneid.is_unique
        observed=table.set_index("Geneid").iloc[:,0]
        if order is None: order=observed.index
        if set(order)!=set(observed.index): raise ValueError("Inconsistent NCBI gene universe: "+run)
        counts.append(observed.reindex(order).to_numpy(float))
        records.append(dict(sample=sample,accession=run,unit=str(rep),history=h,suffix=s,biosample=biol,
                            experiment=experiment,analysis=srz,md5=checksum,url=url))
    counts=np.stack(counts)
    assert np.isfinite(counts).all() and counts.min()>=0 and (counts.sum(1)>0).all()
    assert all(str(i).isdigit() for i in order)
    gid=order.to_numpy(str)
    info=args.gene_info or source(args.raw,GENE_INFO)
    tab=pd.read_csv(info,sep="\t",dtype=str,usecols=["#tax_id","GeneID","Symbol"],keep_default_na=False)
    tab=tab[(tab["#tax_id"]=="9606") & tab.Symbol.ne("-")]
    assert tab.GeneID.is_unique
    lookup=dict(zip(tab.GeneID,tab.Symbol))
    sym=np.array([lookup.get(i,"") for i in gid])
    freq=Counter(sym)
    gene=np.array([g if g and freq[g]==1 else "GeneID:"+i for g,i in zip(sym,gid)])
    assert len(set(gene))==len(gene)
    cols={k:np.asarray([r[k] for r in records]) for k in ("sample","accession","unit","history","suffix","biosample","experiment")}
    data=dict(expression=np.log1p(counts*1e6/counts.sum(1,keepdims=True)),counts=counts,
              gene=gene,gene_id=gid,gene_symbol=sym,collection_hour=np.full(12,32),**cols)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**data)
    receipt=dict(study="E-MTAB-9923",ena_project="PRJEB42047",paper="https://doi.org/10.26508/lsa.202101080",
        accession_source="https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-9923",
        metadata_source=SDRF,metadata_sha256=SDRF_SHA,run_index=S3+"/content.tsv",
        gene_annotation_source=str(info) if args.gene_info else GENE_INFO,gene_info_sha256=sha256(info.read_bytes()).hexdigest(),
        samples=records,genes=len(gene),distinct_symbol_rows=sum(not g.startswith("GeneID:") for g in gene),
        fractional_count_entries=int(np.count_nonzero(counts!=np.floor(counts))),
        scale="Natural log1p counts per million, all downloaded NCBI gene features in each denominator. Raw fractional feature counts are preserved.",
        assay="NCBI uniform gene-level reanalysis of the original total RNA-seq runs. The author analyzed intronic counts for nascent transcription; BioStudies publishes only three aggregate intronic DESeq2 contrasts.",
        intervention="0 = 0.1% ethanol vehicle, 1 = 100 nM dexamethasone. Priming 4 h, washout 24 h, second exposure 4 h, endpoint 32 h. No RNA from a separate t=28 h cut.",
        unit_definition="Publisher-numbered biological replicates within each condition. Same numbers across the four arms do not establish parent-flask pairing or single-cell trajectories.")
    args.out.with_suffix(".source.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True,help="Remote source cache")
    p.add_argument("--out",type=Path,required=True,help="Output NPZ path")
    p.add_argument("--gene-info",type=Path,help="Optional frozen NCBI Homo_sapiens.gene_info.gz")
    main(p.parse_args())
