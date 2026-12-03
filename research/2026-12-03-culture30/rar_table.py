import ctypes as C,ctypes.util,glob
from pathlib import Path
lib=C.CDLL(ctypes.util.find_library('archive'))
def fn(n,r,*a):
 f=getattr(lib,n);f.restype=r;f.argtypes=list(a);return f
vp=C.c_void_p;cp=C.c_char_p;I=C.c_int
new=fn('archive_read_new',vp);support=fn('archive_read_support_format_all',I,vp);filters=fn('archive_read_support_filter_all',I,vp);op=fn('archive_read_open_filename',I,vp,cp,C.c_size_t);nxt=fn('archive_read_next_header',I,vp,C.POINTER(vp));name=fn('archive_entry_pathname',cp,vp);size=fn('archive_entry_size',C.c_int64,vp);read=fn('archive_read_data',C.c_ssize_t,vp,vp,C.c_size_t);close=fn('archive_read_free',I,vp)
for f in sorted(glob.glob('*.rar')):
 h=new();support(h);filters(h);assert op(h,f.encode(),8192)==0
 while True:
  e=vp();status=nxt(h,C.byref(e))
  if status==1:break
  assert status>=-20,status
  p=name(e).decode(errors='replace');n=size(e);print(f,p,n)
  if p.lower().endswith(('.csv','.xlsx','.xls','.pzfx','.prism','.txt','.xml')) and n<15000000:
   buff=C.create_string_buffer(n);got=read(h,buff,n);assert got==n
   out=Path('supp_tables')/Path(f).stem/Path(p.replace('\\','/')).name;out.parent.mkdir(exist_ok=True,parents=True);out.write_bytes(buff.raw[:n])
 close(h)
