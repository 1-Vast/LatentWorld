import json,time,requests,concurrent.futures
from urllib.parse import urlparse
urls=[
'https://figshare.com/ndownloader/files/45451363',
'https://api.figshare.com/v2/file/download/45451363',
'https://ndownloader.figshare.com/files/45451363',
'https://s3-eu-west-1.amazonaws.com/pfigshare-u-files/45451363/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip',
'https://pfigshare-u-files.s3.eu-west-1.amazonaws.com/45451363/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip',
'https://api.figshare.com/v2/articles/25266697',
'https://gdsc-combinations.depmap.sanger.ac.uk/']
def test(url):
 try:
  q=requests.get(url,params={'probe':str(time.time_ns())},headers={'Range':'bytes=0-500'},stream=True,timeout=10)
  print(url, q.status_code,len(q.history), urlparse(q.url).hostname,q.headers.get('Content-Range'),next(q.iter_content(64)),flush=True)
 except Exception as e: print(url,str(e)[:200],flush=True)
with concurrent.futures.ThreadPoolExecutor(9) as pool: list(pool.map(test,urls))
