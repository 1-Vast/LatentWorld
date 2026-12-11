"""Download six independently profiled parental stocks from the CCLE 2019 study."""
import concurrent.futures,gzip,hashlib,json
from pathlib import Path
import urllib.request
ROOT=Path(__file__).parent/"raw"
STUDY="https://www.cbioportal.org/api/molecular-profiles/ccle_broad_2019_rna_seq_mrna/molecular-data/fetch?projection=DETAILED"
SAMPLES=["HCC2279_LUNG","HCC2935_LUNG","HCC4006_LUNG","HCC827_LUNG","NCIH1975_LUNG","PC9_LUNG"]
def fetch(s):
 p=ROOT/(s+".tsv.gz")
 if p.exists():return
 req=urllib.request.Request(STUDY,data=json.dumps({"sampleIds":[s]}).encode(),headers={"Content-Type":"application/json","Accept":"application/json"})
 with urllib.request.urlopen(req,timeout=150) as f:
  rows=json.load(f)
 assert all(r["sampleId"]==s for r in rows) and len(rows)>3000,(s,len(rows))
 data=sorted((r["gene"]["hugoGeneSymbol"],r["value"]) for r in rows if r.get("value") is not None)
 part=p.with_suffix(".part")
 with gzip.open(part,"wt") as f:
  f.writelines(f"{g}\t{v}\n" for g,v in data)
 part.rename(p)
 print(s,len(data),flush=True)
if __name__=="__main__":
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for result in pool.map(fetch,SAMPLES):pass
