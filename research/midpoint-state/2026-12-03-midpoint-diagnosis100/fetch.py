"""Bounded, retryable public downloads directly into the remote raw directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json,os,sys,time
ROOT=Path("raw")
def get(task):
 name,links=task
 path=ROOT/name
 if path.exists():return
 for attempt in range(3):
  for url in links:
   tmp=path.with_suffix(path.suffix+".part")
   try:
    with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=20) as r,tmp.open("wb") as f:
     size=0; h=hashlib.sha256()
     while True:
      block=r.read(1024*512)
      if not block:break
      size+=len(block)
      if size>150_000_000:raise ValueError("outside processed-data scope")
      h.update(block);f.write(block)
    sig=tmp.open("rb").read(10)
    if name.endswith(".gz") and not sig.startswith(b"\x1f\x8b"):raise ValueError("expected gzip")
    if name.endswith((".xlsx",".zip",".tar.gz.xlsx")) and not sig.startswith(b"PK"):raise ValueError("expected zip")
    if name.endswith(".pdf") and not sig.startswith(b"%PDF"):raise ValueError("expected pdf")
    if size<100:raise ValueError("short response")
    tmp.rename(path);path.with_name(name+".receipt").write_text(json.dumps(dict(url=url,bytes=size,sha256=h.hexdigest())))
    print("OK",name,size,flush=True);return
   except Exception as e:
    print("retry",name,type(e).__name__,str(e)[:90],flush=True)
  time.sleep(1)
if __name__=="__main__":
 with ThreadPoolExecutor(12) as ex:list(ex.map(get,json.loads(Path(sys.argv[1]).read_text()).items()))
