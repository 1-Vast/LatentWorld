"""Preserve the metadata of two studies before selecting individual RNA runs."""
import csv
import gzip
import re
from io import StringIO
from pathlib import Path

import requests


def main():
    out=Path("sources")
    out.mkdir(exist_ok=True)
    for gse,uri in (("GSE72488","GSE72488"),("GSE212776","GSE212776-GPL19057")):
        dest=out/(uri+".series.txt.gz")
        if not dest.exists():
            url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/matrix/{uri}_series_matrix.txt.gz"
            r=requests.get(url,timeout=40)
            r.raise_for_status()
            gzip.decompress(r.content)
            dest.write_bytes(r.content)
        meta={}
        for line in csv.reader(StringIO(gzip.decompress(dest.read_bytes()).decode()),delimiter="\t"):
            if len(line)>1:meta.setdefault(line[0],[]).append(line[1:])
        names=meta["!Sample_geo_accession"][0]
        ids=[j for j,s in enumerate(names) if (gse=="GSE72488" and 1863169<=int(s[3:])<=1863186) or (gse=="GSE212776" and 6547569<=int(s[3:])<=6547580)]
        assert len(ids)==(18 if gse=="GSE72488" else 12),(gse,len(ids),names)
        study=next(u.split("/")[-1] for row in meta["!Series_relation"] for u in row if "bioproject" in u)
        dest2=out/(gse+".runs.tsv")
        if not dest2.exists():
            r=requests.get("https://www.ebi.ac.uk/ena/portal/api/filereport",params=dict(accession=study,result="read_run",fields="run_accession,experiment_accession,sample_accession,experiment_title,library_strategy",format="tsv",limit=0),timeout=45)
            r.raise_for_status();dest2.write_bytes(r.content)
        runs=list(csv.DictReader(StringIO(dest2.read_text()),delimiter="\t"))
        entries=[]
        for j in ids:
            srx=next(re.search(r"SRX\d+",row[j]).group() for row in meta["!Sample_relation"] if "SRX" in row[j])
            matching=[x for x in runs if x["experiment_accession"]==srx]
            assert len(matching)==1 and matching[0]["library_strategy"]=="RNA-Seq",(srx,matching)
            entries.append((names[j],meta['!Sample_title'][0][j],matching[0]['run_accession'],srx,matching[0]['sample_accession']))
        with (out/(gse+".selected.tsv")).open('w') as f:
            w=csv.writer(f,delimiter="\t");w.writerow(('gsm','title','run','experiment','sample'));w.writerows(entries)
        print(gse,[x[2] for x in entries],flush=True)


if __name__=="__main__":main()

