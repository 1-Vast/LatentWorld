from scout import get,D
import zipfile,hashlib,json,io
from pathlib import Path
tree=json.load(open('howard-tree.json'));commit=tree['sha'];link='https://codeload.github.com/brocklab/Drug-Response-Dynamics-Model-Calibration/zip/'+commit
r=get(link,22);buf=r.content;assert len(buf)<15_000_000;z=zipfile.ZipFile(io.BytesIO(buf));root=z.namelist()[0];expected={p['path']:p for p in tree['tree'] if p['type']=='blob'};out=D/'howard';out.mkdir(exist_ok=True);n=0
for member in z.namelist():
 path=member[len(root):];f=Path(path)
 if path not in expected or not (path.endswith(('.xlsx','.md')) or f.name=='Calibrate_Growth_Models.m'):continue
 assert not f.is_absolute() and '..' not in f.parts
 b=z.read(member);assert len(b)==expected[path]['size'] and hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==expected[path]['sha']
 dest=out/f;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b);n+=1
(D/'howard-receipt.json').write_text(json.dumps(dict(commit=commit,url=link,archive_bytes=len(buf),sha256=hashlib.sha256(buf).hexdigest(),verified_files=n),indent=2));print('verified',n)
