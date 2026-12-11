"""Transfer two official Figshare objects to the authorized research storage without local data files."""
import concurrent.futures, getpass, hashlib, sys, requests, paramiko
from pathlib import PurePosixPath
from time import sleep
host='connect.westb.seetacloud.com'
destination=PurePosixPath(sys.argv[1])
c=paramiko.SSHClient()
c.load_system_host_keys()
c.connect(host,port=31447,username='root',password=getpass.getpass(),look_for_keys=False,allow_agent=False,timeout=20)
def copy(job):
 name,id,size,md5=job
 u='https://ndownloader.figshare.com/files/'+str(id)
 path=str(destination/(name+'.relaypart'))
 with c.open_sftp() as sftp:
  with sftp.file(path,'wb',bufsize=1048576) as out:
   out.set_pipelined(True)
   h=hashlib.md5(); total=0
   for start in range(0,size,8<<20):
    stop=min(size-1,start+(8<<20)-1)
    for trial in range(5):
     try:
      q=requests.get(u,headers={'Range':f'bytes={start}-{stop}'},timeout=40)
      q.raise_for_status()
      assert q.status_code==206 and q.headers['content-range']==f'bytes {start}-{stop}/{size}' and len(q.content)==stop-start+1
      break
     except Exception:
      if trial==4: raise
      sleep(1+trial)
    out.write(q.content);h.update(q.content);total+=len(q.content)
    if start%(32<<20)==0: print(name,total,flush=True)
  assert total==size and h.hexdigest()==md5
  sftp.rename(path,str(destination/name)); print(name,'verified',total,md5,flush=True)
jobs=[('wells.zip',45451363,241088863,'ff3dab95ad59a1c956e3b11c397dcbd8'),('summary.csv',44311796,8026089,'a50cab826d6fda7853a54bad97f23e15')]
with concurrent.futures.ThreadPoolExecutor(2) as e: list(e.map(copy,jobs))
c.close()
