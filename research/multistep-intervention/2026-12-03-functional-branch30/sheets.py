"""Read cells from public OOXML tables without optional Excel packages."""
from pathlib import Path
import zipfile,xml.etree.ElementTree as E,re
def sheetnames(f):
 with zipfile.ZipFile(f) as z:
  return [x.get("name") for x in E.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")]
def rows(f,idx=0):
 with zipfile.ZipFile(f) as z:
  strings=["".join(x.itertext()) for x in E.fromstring(z.read("xl/sharedStrings.xml"))] if "xl/sharedStrings.xml" in z.namelist() else []
  with z.open(f"xl/worksheets/sheet{idx+1}.xml") as fd:
   for _,node in E.iterparse(fd,events=["end"]):
    if not node.tag.endswith("}row"):continue
    values=[]
    for c in node.findall("{*}c"):
     ref=re.match("[A-Z]+",c.get("r"))[0]
     col=0
     for s in ref:col=col*26+ord(s)-64
     while len(values)<col:values.append(None)
     v=c.findtext("{*}v")
     if c.get("t")=="s" and v is not None:v=strings[int(v)]
     elif c.get("t")=="inlineStr":v="".join(c.find("{*}is").itertext())
     elif v is not None:
      try:v=float(v)
      except ValueError:pass
     values[col-1]=v
    yield values
    node.clear()
if __name__=="__main__":
 import sys,itertools
 for f in sys.argv[1:]:
  print(Path(f).name,sheetnames(f))
  for idx in range(min(3,len(sheetnames(f)))):
   for row in itertools.islice(rows(f,idx),2): print(str(row[:15])[:350])
