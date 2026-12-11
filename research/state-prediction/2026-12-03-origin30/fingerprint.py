import json,io,zipfile,re
from pathlib import Path
from openpyxl import load_workbook
import numpy as np
z=zipfile.ZipFile('yang.zip');data=np.load('trajectories.npz');out={}
for variant in ['2dint','2wkint']:
 rr=list(load_workbook(io.BytesIO(z.read('Data/MCF7_Varied_DoseNum_'+variant+'.xlsx')),read_only=True,data_only=True)['All'].iter_rows(max_row=9,values_only=True));w=[re.search(r'\(([A-H]\d+)\)',s)[1] for s in rr[0][1:]];vv=np.array([r[1:] for r in rr[1:]],float)
 for p in ['GH1915','GH1818','GH1910','GH1911']:
  a=data[p+'_v'];names=list(data[p+'_w']);t=data[p+'_t'];e=t-t[0];common=sorted(set(w)&set(names));wx=[w.index(u) for u in common];xx=[names.index(u) for u in common];a=a[np.array([np.argmin(abs(e-r[0])) for r in rr[1:]])][:,xx];b=vv[:,wx];x=(a-a.mean(1,keepdims=True)).ravel();y=(b-b.mean(1,keepdims=True)).ravel()
  out[variant+'/'+p]=dict(wells=len(common),corr=float(np.corrcoef(x,y)[0,1]),first_only=float(np.corrcoef(a[0],b[0])[0,1]))
Path('overlap.json').write_text(json.dumps(out,indent=2));print(out)
