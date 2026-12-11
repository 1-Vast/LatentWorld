import concurrent.futures,requests,struct,zlib,getpass,paramiko,sys,time
url='https://ndownloader.figshare.com/files/45451363'
def read(span):
 a,b=span
 for t in range(4):
  try:
   q=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=30); assert q.headers['content-range']==f'bytes {a}-{b}/241088863' and len(q.content)==b-a+1;return q.content
  except Exception:
   if t==3:raise
   time.sleep(1+t)
if __name__=='__main__':
 c=paramiko.SSHClient();c.load_system_host_keys(); c.connect('connect.westb.seetacloud.com',port=31447,username='root',password=getpass.getpass(),look_for_keys=False,allow_agent=False,timeout=20)
 b=read((241057000,241088862));i=b.find(b'PK\x01\x02')
 while i!=-1:
  h=struct.unpack_from('<4s6H3I5H2I',b,i);name=b[i+46:i+46+h[10]].decode()
  if 'GDSC_010' in name:break
  i=b.find(b'PK\x01\x02',i+46+h[10])
 assert i>=0; off=h[-1]; size=h[8];v=struct.unpack_from('<4s5H3I2H',read((off,off+200)));start=off+30+v[-1]+v[-2]
 spans=[(s,min(s+(4<<20)-1,start+size-1)) for s in range(start,start+size,4<<20)]
 with c.open_sftp() as sf, concurrent.futures.ThreadPoolExecutor(9) as pool:
  loc=sys.argv[1]+'/010.deflate';crc=0;dec=zlib.decompressobj(-15);total=0
  with sf.file(loc+'.part','wb',bufsize=1024*1024) as out:
   out.set_pipelined(True)
   for payload in pool.map(read,spans):
    out.write(payload);p=dec.decompress(payload);total+=len(p);crc=zlib.crc32(p,crc)
  assert crc==h[7] and total==h[9] and dec.eof
  sf.rename(loc+'.part',loc);print(name,total,hex(crc),flush=True)
 c.close()
