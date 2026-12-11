"""Enumerate only published folder and processed file links from the authors' public share."""
import base64,re,sys,requests
from urllib.parse import unquote,urlsplit
ROOT="https://www.dropbox.com/scl/fo/ypo6kxbx314nwbtwg1ei8/APgWeR0t0Y2-o5ETx89aK4g?rlkey=pa2jv5wldexz43m6t1rl27erx&dl=0"
def listing(url):
 page=requests.get(url,timeout=30)
 page.raise_for_status()
 links={}
 for row in re.findall(r'registerStreamedPrefetch\((.*?)\)',page.text):
  vals=[base64.b64decode(x+'===') for x in re.findall(r'"([a-zA-Z0-9/+=_-]+)"',row)]
  if not vals or b'FolderEntr' not in vals[0]:continue
  for value in vals[1:]:
   for match in re.findall(rb'https://www\.dropbox\.com/scl/[^"\s\x00-\x1f]+?&dl=0',value):
    link=match.decode();name=unquote(urlsplit(link).path.split('/')[-1])
    if link!=url and len(name)>0:links[name]=link
 return links
if __name__=='__main__':
 links=listing(ROOT)
 for key in sys.argv[1:]:links=listing(links[key])
 for k,v in links.items(): print(k,v)
