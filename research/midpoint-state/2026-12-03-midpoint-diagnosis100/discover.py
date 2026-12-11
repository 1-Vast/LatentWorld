"""Read official file listings and authors' public data links on the research host."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import json, re
from xml.etree import ElementTree as ET
ROOT=Path("raw")
U={
 "buschxml":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12247746/fullTextXML",
 "paper":"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI%3A10.1038%2Fs41467-020-16212-w&format=json",
 "buschgeo":"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310838/suppl/",
 "alkgeo":"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144282/suppl/",
 "alkhtml":"https://www.nature.com/articles/s41467-020-16212-w",
 "buschmeta":"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE310838&targ=self&form=text&view=full",
 "rajgithub":"https://api.github.com/orgs/rajlabcode/repos?per_page=100",
 "githubquery":"https://api.github.com/search/repositories?q=%22drug%20sensitivity%22%20Busch",
 "jats":"https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC12247746",
}
def fetch(item):
 k,url=item
 try:
  with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=12) as r: raw=r.read(5000000)
  (ROOT/k).write_bytes(raw)
  s=raw.decode(errors="replace")
  if k in ("buschxml","alkhtml"):
   result=[w for w in re.findall(r'(?:href="|https?://)[^\s<>"\']+',s) if re.search(r'github|figshare|zenodo|mediaobjects|GSE|dryad|dropbox|osf\.io',w,re.I)]
  elif k in ("buschgeo","alkgeo"):result=re.findall('href="([^"]+)"',s)
  elif k=="rajgithub":result=[d["name"] for d in json.loads(s) if re.search('drug|busch|resist|clone',d["name"],re.I)]
  else:result=[s[:1600]]
  print(k,len(s),str(list(dict.fromkeys(result)))[:3800],flush=True)
 except Exception as e:print(k,type(e).__name__,str(e)[:120],flush=True)
if __name__=="__main__":
 with ThreadPoolExecutor(12) as ex:list(ex.map(fetch,U.items()))
