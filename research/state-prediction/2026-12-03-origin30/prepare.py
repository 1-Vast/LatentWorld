from pathlib import Path
import re,json,io,zipfile,os,csv,hashlib
from datetime import datetime
from collections import Counter
from openpyxl import load_workbook
import numpy as np
old=Path(os.environ.get('BASEOLD','/root/autodl-tmp/lcw_culture30_20261203.n3DUWt'));root=old/'howard/Raw Data'
starts={'BT474':['2019-07-03 13:00','2019-07-03 13:10','2019-12-16 12:00','2018-10-28 22:30'],'MCF7':['2019-04-09 12:30','2019-04-09 12:40','2019-05-22 13:10','2018-08-16 14:20'],'MDA-MB-231':['2019-03-31 17:00','2019-04-07 13:00','2020-01-28 13:45','2019-04-07 13:15']}
dose_ref={'BT474':35.,'MCF7':75.,'MDA-MB-231':200.}
def robust_slope(t,y):
 if len(t)<2:return np.nan
 return float(24*np.median([(b-a)/(tb-ta) for i,(ta,a) in enumerate(zip(t,y)) for tb,b in zip(t[i+1:],y[i+1:]) if tb>ta]))
def features(t,y,origin):
 pre=np.flatnonzero((t<t[origin]-.2)&(t>=t[origin]-48)&np.isfinite(y))
 if len(pre)<3:return None
 tt=t[pre];v=y[pre];n=len(tt);k=max(2,int(np.ceil(n*.55)))
 whole=robust_slope(tt,v);recent=robust_slope(tt[-k:],v[-k:]);early=robust_slope(tt[:k],v[:k])
 slope,intercept=np.polyfit(tt,v,1)
 return np.array([intercept,whole,recent,early,recent-early,np.std(v-(slope*tt+intercept)),tt[-1]-tt[0],v[-1],len(pre)])
rows=[];manifest={};pre_hash={};raw={}
def add(name,line,batch,kind,t,v,cols,reg,doses,source,horizons,test=False):
 t=np.array(t);v=np.asarray(v,float); v[v<0]=np.nan;y=np.log1p(v);o=np.flatnonzero(t<=0)[-1];X=[features(t,s,o) for s in y.T]
 for j,(well,group) in enumerate(cols):
  x=X[j]
  if x is None:continue
  dose=doses[j];eligible=[k for k in range(len(cols)) if X[k] is not None and doses[k]==dose and (reg[k] is not None)];peers=[k for k in eligible if k!=j]
  if not peers or reg[j] is None:continue
  peer=np.median(np.array([X[k] for k in peers]),axis=0)
  for h in horizons:
   if h>reg[j]+.01:continue
   mi=np.flatnonzero(t<h-.05)[-1];ei=int(np.argmin(abs(t-(h+36))))
   ca=np.flatnonzero(t<=t[mi]-12);l=ca[-1] if len(ca) else mi
   if h-t[mi]>10 or not np.all(np.isfinite(y[[o,mi,l],j])):continue
   endval=float(y[ei,j]-y[o,j]) if np.isfinite(y[ei,j]) else None
   seq=abs(h-reg[j])<=.02 and not np.isinf(reg[j]);free=reg[j]>=h+42
   rows.append(dict(plate=name,batch=batch,line=line,split=kind,well=well,group=group,dose=float(dose),h=float(h),ref_dose=dose_ref[line],actual_t0=float(t[o]),actual_tm=float(t[mi]),actual_te=float(t[ei]),first_h=float(t[o]),last_input=float(t[np.flatnonzero((t<t[o]-.2)&np.isfinite(y[:,j]))[-1]]),m=float(y[mi,j]-y[o,j]),mid_abs=float(y[mi,j]),late=float((y[mi,j]-y[l,j])*24/(t[mi]-t[l])) if mi!=l else None,end=endval,action=1 if seq else 0 if free else -1,x=x.tolist(),peer=peer.tolist(),source=source))
 raw[name]=dict(t=t,v=v,w=np.array([z[0] for z in cols]));manifest[name]=dict(batch=batch,source=source,line=line,kind=kind,n_wells=len(cols),dose_levels=sorted(set(doses)),horizons=horizons,pre_n=int(sum(t<0)))
for p in sorted(root.glob('*.xlsx')):
 line=p.name.split('_')[0];idx=3 if 'Concentration' in p.name else 2 if 'Serial' in p.name else 0 if 'pt1' in p.name else 1
 it=iter(load_workbook(p,read_only=True,data_only=True).active.values);plate=re.search(r'GH\d+',next(it)[0]).group();st=datetime.fromisoformat(starts[line][idx]);batch=line+'_'+st.date().isoformat()
 for header in it:
  if header[1]=='Elapsed':break
 cols=[];reg=[];doses=[]
 for xx in header[2:]:
  loc=re.search(r'\(([A-H]\d+)\)$',xx);well=loc.group(1);g=xx[:loc.start()].strip();cols.append((well,g));dose=dose_ref[line]
  if idx==3:
   mm=re.search(r'Dox\s*([0-9.]+)\s*nM',g,re.I);dose=float(mm[1]) if mm else 0.;r=np.inf
  elif idx==2:r=np.inf if int(g.split()[0])==1 else {'MCF7':72,'BT474':24,'MDA-MB-231':70.25}[line]
  elif g=='STC':r=None
  else:r=np.inf if 'Treat' in g else 24*(1+int(g.split()[0]))
  reg.append(r);doses.append(dose)
 data=[r for r in it if isinstance(r[0],datetime)];t=[(r[0]-st).total_seconds()/3600 for r in data];v=[r[2:2+len(cols)] for r in data]
 kind='fresh_dose' if idx==3 else 'omit' if plate=='GH1908' else 'development'
 add(plate,line,batch,kind,t,v,cols,reg,doses,str(p),[24,72,144,240,334.05] if idx!=3 else [24,72])
z=zipfile.ZipFile('yang.zip');name='Data/MCF7_Varied_DoseNum_2wkint.xlsx';rr=list(load_workbook(io.BytesIO(z.read(name)),read_only=True,data_only=True)['All'].values);labels=rr[0][1:]
cols=[(re.search(r'\(([A-H]\d+)\)',s)[1],s.split(' (')[0]) for s in labels]
st=48.0333;mid=382.08333;data=[r for r in rr[1:] if isinstance(r[0],(float,int))]
add('Yang14d','MCF7','MCF7_Yang14d','fresh_branch',[r[0]-st for r in data],[r[1:] for r in data],cols,[np.inf if g.startswith('1 ') else mid-st for _,g in cols],[75.]*len(cols),name,[24,72,round(mid-st,2)])
Path('panel.json').write_text(json.dumps(rows,allow_nan=False));Path('inputs.json').write_text(json.dumps(manifest,indent=2));np.savez_compressed('trajectories.npz',**{k+'_'+v:arr for k,g in raw.items() for v,arr in g.items()})
print('rows',len(rows),'wells',len(set((r['plate'],r['well']) for r in rows)))
for p,m in manifest.items():print(p,m['kind'],m['n_wells'],m['pre_n'],sum(r['plate']==p and r['h']==24 and r['dose']==r['ref_dose'] for r in rows))
