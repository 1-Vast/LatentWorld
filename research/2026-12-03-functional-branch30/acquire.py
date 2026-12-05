"""Fetch public, study-specific assets on the authorized host, checking content and size."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, os, shutil, sys, time, urllib.request, zipfile, gzip
BASE=Path(__file__).parent
ROOT=BASE/"raw"
SP="https://static-content.springer-cdn.net/esm/art%3A10.1186%2Fs40164-026-00831-y/MediaObjects/"
A={
 "jci_figs.pdf":"https://insight.jci.org/articles/view/158060/sd/1",
 "jci_4.xlsx":"https://insight.jci.org/articles/view/158060/sd/3",
 "jci_5.xlsx":"https://insight.jci.org/articles/view/158060/sd/4",
 "jci_main.pdf":"https://df6sxcketz7bb.cloudfront.net/manuscripts/158000/158060/jci.insight.158060.v1.pdf",
 "jci_rna.gz":"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE212nnn/GSE212014/suppl/GSE212014_counts.txt.gz",
 "paca.gz":"https://raw.githubusercontent.com/remynicolle/PaCaOmicsDATA/master/RNA/Human-Tumor_rawcount_Transcriptome.tsv.gz",
}
for n,ext in ((13,"xlsx"),(14,"xlsx"),(15,"xlsx"),(16,"csv"),(17,"xlsx")):
 A["onco"+str(n)+"."+ext]=SP+"40164_2026_831_MOESM"+str(n)+"_ESM."+ext
def fetch(name):
 url=A[name]; path=ROOT/name
 partial=path.with_suffix(path.suffix+".downloading")
 try:
  if not path.exists():
   req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
   with urllib.request.urlopen(req,timeout=45) as resp, partial.open("wb") as fp:
    shutil.copyfileobj(resp,fp,1024*1024)
   if name.endswith("xlsx"):
    with zipfile.ZipFile(partial) as z: assert z.testzip() is None
   if name.endswith("gz"):
    with gzip.open(partial,"rb") as f: assert f.read(30)
   if name.endswith("pdf"): assert partial.open("rb").read(4)==b"%PDF"
   if name.endswith("csv"): assert b"<html" not in partial.open("rb").read(200).lower()
   partial.rename(path)
  return (name,dict(src=url,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 except Exception as e:
  return (name,dict(src=url,error=str(e)))
if __name__=="__main__":
 with ThreadPoolExecutor(max_workers=10) as pool: records=dict(pool.map(fetch,sys.argv[1:] or A))
 f=ROOT/("receipt_"+str(time.time_ns())+".json"); f.write_text(json.dumps(records,indent=2))
 for k,v in records.items(): print(k,v.get("bytes",v.get("error")))
