import re, json,hashlib,collections
from datetime import datetime
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
base=Path('howard/Raw Data')
starts={'BT474':['2019-07-03 13:00','2019-07-03 13:10','2019-12-16 12:00'],'MCF7':['2019-04-09 12:30','2019-04-09 12:40','2019-05-22 13:10'],'MDA-MB-231':['2019-03-31 17:00','2019-04-07 13:00','2020-01-28 13:45']}
rows=[];samples=[];rng=np.random.default_rng(300041)
def slope(t,y,h,w):
 i=np.where((t<=h)&(t>=h-w)&np.isfinite(y))[0]
 if len(i)<2 or t[i[-1]]-t[i[0]]<3:return np.nan
 return float(24*np.polyfit(t[i]-t[i[0]],y[i],1)[0])
def clean_header(x):
 m=re.search(r'\(([A-H]\d+)\)$',str(x));assert m;return re.sub(r'\s*\([A-H]\d+\)$','',str(x)),m[1]
for fname in sorted(base.glob('*.xlsx')):
 if 'Concentration' in fname.name:continue
 line=fname.name.split('_')[0];typ=2 if 'Serial' in fname.name else (0 if 'pt1' in fname.name else 1)
 it=iter(load_workbook(fname,read_only=True,data_only=True).active.values);first=next(it);plate=re.search('GH[0-9]+',first[0])[0]
 for row in it:
  if row[1] is not None:break
 cols=[clean_header(x) for x in row[2:]];data=[r for r in it if isinstance(r[0],datetime)]
 start=datetime.fromisoformat(starts[line][typ]);tt=np.array([(r[0]-start).total_seconds()/3600 for r in data])
 v=np.array([r[2:2+len(cols)] for r in data],dtype=float)
 groups=collections.defaultdict(list)
 for j,(g,well) in enumerate(cols):groups[g].append(j)
 sched={};split={}
 for g,ids in groups.items():
  if g=='STC':continue
  n=int(re.match('[0-9]+',g)[0])
  if typ==2:
   if n>2:continue
   sched[g]=np.inf if n==1 else {'BT474':24,'MCF7':72,'MDA-MB-231':70.25}[line]
  else:sched[g]=np.inf if 'Treat' in g else 24*(1+n)
  assert len(ids)==12
  for k,j in enumerate(rng.permutation(ids)):split[j]='external' if typ==2 else ('fit' if k<6 else 'dev' if k<9 else 'internal')
 for d in sorted(set(sched.values())-{np.inf}):
  if not any(h>d+40 for h in sched.values()):continue
  mi=np.flatnonzero(tt<d-2)[-1];oi=np.flatnonzero(tt<=0)[-1];ei=np.argmin(abs(tt-(d+36)))
  assert abs(tt[ei]-d-36)<=5 and -9<=tt[oi]<=0 and 0<d-tt[mi]<11
  for g,h in sched.items():
   if h<d or d<h<=d+40:continue
   for j in groups[g]:
    y=np.log1p(v[:,j]);assert np.isfinite(y[oi]) and np.isfinite(y[mi]) and np.isfinite(y[ei])
    o=y[oi];m=y[mi];e=y[ei];x=[o,slope(tt,y,tt[oi],26),slope(tt,y,tt[oi],15)]
    mid=[m-o,slope(tt,y,tt[mi],26),slope(tt,y,tt[mi],15)]
    if not np.all(np.isfinite(x+mid)):continue
    rows.append([line,plate,g,cols[j][1],split[j],d,int(h==d),tt[oi],tt[mi],tt[ei],*x,*mid,e-o])
    samples.append(dict(file=fname.name,well=cols[j][1],decision=float(d),group=g,origin_iso=data[oi][0].isoformat(),middle_iso=data[mi][0].isoformat(),end_iso=data[ei][0].isoformat(),origin=float(v[oi,j]),middle=float(v[mi,j]),end=float(v[ei,j])))
import csv
with open('rows.csv','w') as f:
 w=csv.writer(f);w.writerow('line plate protocol well split hour a t0 tm ty o grow short m mg ms y'.split());w.writerows(rows)
Path('samples.json').write_text(json.dumps(samples))
print('count',len(rows),collections.Counter(r[4] for r in rows),'plates',collections.Counter(r[1] for r in rows))
for p in sorted(set(r[1] for r in rows)):
 rr=[r for r in rows if r[1]==p];print(p,sorted(set(r[5] for r in rr)),len(set(r[3] for r in rr)),(min(r[9]-r[5] for r in rr),max(r[9]-r[5] for r in rr)))
