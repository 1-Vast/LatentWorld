"""Fetch exact authorized processed GEO files; reuse retained files and verify gzip CRC."""
import argparse,gzip,hashlib,json
from pathlib import Path
import requests

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
 urls={}
 for acc in ['GSE11415','GSE16992','GSE20059','GSE224489','GSE294800']:
  name=acc+'_series_matrix.txt.gz';urls[name]=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/matrix/{name}'
 for gpl in ['GPL1261','GPL6887']:urls[gpl+'.soft']=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=full'
 urls['GSE224489_counts.txt.gz']='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE224nnn/GSE224489/suppl/GSE224489_C2C12_differentiation_all_samples_reads_count.txt.gz'
 urls['GSE294800_GE_CPM.txt.gz']='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE294nnn/GSE294800/suppl/GSE294800_GE_CPM.txt.gz'
 receipt=[]
 for name,url in urls.items():
  path=a.root/name;reused=path.exists()
  if not reused:
   partial=a.root/(name+'.part')
   if partial.exists():raise FileExistsError(f'Inspect unfinished transfer: {partial}')
   with requests.get(url,stream=True,timeout=(20,180)) as response:
    response.raise_for_status();transferred=0
    with partial.open('xb') as stream:
     for chunk in response.iter_content(1024*1024):
      transferred+=len(chunk)
      if transferred>100_000_000:raise ValueError('Processed-file transfer exceeded 100 MB guard')
      stream.write(chunk)
   partial.rename(path)
  if name.endswith('.gz'):
   with gzip.open(path,'rb') as handle:
    while handle.read(1024*1024):pass
  elif '!platform_table_begin' not in path.read_text(encoding='utf-8'):raise ValueError('Expected platform SOFT table')
  receipt.append(dict(file=str(path),source_url=url,reused=reused,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),official_checksum=None,readability='passed'))
  print(name,path.stat().st_size,'reused' if reused else 'downloaded',flush=True)
 (a.root/'download_receipts.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
