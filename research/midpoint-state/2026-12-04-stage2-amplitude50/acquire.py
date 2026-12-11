"""Retrieve the author's versioned ES-CS files and verify their Git object identities."""
import hashlib,json,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
COMMIT='71ab4105fd4f456566af6688d3f94daf9e674132'
REPO='jessicascarborough/ES-CS-evolution'
raw=Path('raw');raw.mkdir(exist_ok=True)
tree=json.load(urllib.request.urlopen('https://api.github.com/repos/'+REPO+'/git/trees/'+COMMIT+'?recursive=1',timeout=25))
assert tree['sha']==COMMIT and not tree['truncated']
items=[v for v in tree['tree'] if v['path'] in ['Data/'+n+'.rds' for n in ['dr_A673','dr_TTC466','dr_TTC466_edit','expr_data_lab','original_EC50_A673','original_EC50_TTC466','logchange_EC50_seq']]]
def worker(v):
    path=v['path'];out=raw/Path(path).name
    url='https://raw.githubusercontent.com/'+REPO+'/'+COMMIT+'/'+path
    data=out.read_bytes() if out.exists() else urllib.request.urlopen(url,timeout=45).read(4_000_001)
    assert len(data)==v['size'] and hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()==v['sha']
    if not out.exists():out.write_bytes(data)
    return dict(file=str(out),url=url,bytes=len(data),git=v['sha'],sha256=hashlib.sha256(data).hexdigest())
records=list(ThreadPoolExecutor(3).map(worker,items))
Path('sources.json').write_text(json.dumps(dict(commit=COMMIT,files=records),indent=2))
print('source code paths',[(v['path'],v['size']) for v in tree['tree'] if v['type']=='blob' and (v['path'].lower().endswith(('.r','.rmd')) or 'metadata' in v['path'].lower())][-65:])

