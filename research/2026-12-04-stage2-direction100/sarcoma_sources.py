"""Fetch pinned author files needed to identify starting RNA, challenges and replicate assays."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import hashlib,json,requests
OS=('zburkelab/mg63.3-evolution','e9254083eea5519750990ebfa26f0997a93e802e')
ES=('kxlinr/ews-signatures','cf3339178d4cae794a6603638d886bdce3169915')
files=[]
for tag,(repo,commit) in [('os',OS),('es',ES)]:
    tree=requests.get(f'https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1',timeout=30).json()['tree']
    for v in tree:
        p=v['path']
        if v['type']!='blob':continue
        if tag=='os':
            use=p.startswith('Drug Response/') or p in ['RNAseq/count_mat.tsv','RNAseq/count_obs.tsv','RNAseq/Sample names RNAseq.xlsx','RNAseq/Sample names.xlsx','Signatures/Scripts/sig_extraction.Rmd']
        else:
            use=(p.startswith('Data/Collateral Screens/') and p.endswith('_cs_processed.rds') or p in ['Data/Sequencing/counts/all_raw_counts.rds','Data/Collateral Screens/av_trip.rds','Data/Collateral Screens/ec1_cs_raw_all.xlsx'] or p.lower().endswith('.rmd') and ('collateral_screen_' in p.lower() or 'sequencing' in p.lower() and 'process' in p.lower()) and not p.startswith('.'))
        if use:files.append((tag,repo,commit,p,v['size'],v['sha']))
def get(item):
    tag,repo,commit,path,size,sha=item
    url=f'https://raw.githubusercontent.com/{repo}/{commit}/'+quote(path)
    p=Path('raw')/tag/Path(path).name;p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        for attempt in range(3):
            try:
                resp=requests.get(url,timeout=(12,75));resp.raise_for_status()
                if len(resp.content)!=size:raise ValueError('unexpected size')
                p.write_bytes(resp.content);break
            except (ValueError,requests.RequestException):
                if attempt==2:raise
    body=p.read_bytes();assert len(body)==size and hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest()==sha
    return dict(file=str(p),url=url,git_blob=sha,bytes=size,sha256=hashlib.sha256(body).hexdigest())
with ThreadPoolExecutor(8) as ex:rows=list(ex.map(get,files))
Path('sarcoma_sources.json').write_text(json.dumps(rows,indent=2))
print('sources',len(rows),sum(q['bytes'] for q in rows),flush=True)

