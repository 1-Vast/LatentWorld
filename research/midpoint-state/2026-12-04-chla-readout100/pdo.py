"""Read relative AUC replicate dots from the published vector Figure 3B and align passage RNA."""
from pathlib import Path
import re,gzip,json,hashlib
import fitz
import numpy as np
import pandas as pd
from direction import pack,dump
from panels import cpm

IDS=['HO44','HO107','HO163','HO219','HO228']
DRUGS=['5-FU','Gemcitabine','SN-38','Docetaxel','Oxaliplatin']
def extract(published_means=None):
    doc=fitz.open('raw/pdo.pdf');p=doc[33];assert 'Gemcitabine' in p.get_text()
    letters=p.get_text('words');marks=p.get_drawings()
    boxes=[(86,220,250,383),(250,382,250,383),(408,545,250,383),(86,225,427,553),(255,385,427,553)]
    out={};precision=[];medchecks=[]
    for a,(left,right,top,bottom) in zip(DRUGS,boxes):
        words=[(v[4],(v[0]+v[2])/2,(v[1]+v[3])/2) for v in letters]
        ticks=[(float(s),y) for s,x,y in words if s in ['0.25','0.5','0.75','1'] and left-14<x<left+2 and top<y<bottom]
        assert len(ticks)>=3,(a,ticks)
        val,py=map(np.array,zip(*ticks));coef=np.polyfit(py,val,1)
        leave=max(abs(np.polyval(np.polyfit(np.delete(py,k),np.delete(val,k),1),py[k])-val[k]) for k in range(len(val)))
        centres={s:x for s,x,y in words if s in IDS and left<x<right and bottom<y<bottom+12}
        assert set(centres)==set(IDS),(a,centres)
        data={k:{'PaTOM':[],'WNT':[],'mean':[]} for k in IDS}
        for point in marks:
            color=point['fill'];rect=point['rect']
            if not color or not(.9<rect.width<4 and .9<rect.height<4):continue
            x=(rect.x0+rect.x1)/2;y=(rect.y0+rect.y1)/2
            if not(left<x<right and top<y<bottom):continue
            g=min(IDS,key=lambda k:abs(centres[k]-x))
            if abs(centres[g]-x)>4.2:continue
            if color[0]>.84 and .34<color[1]<.6:k='PaTOM'
            elif color[0]<.2 and color[1]>.64:k='WNT'
            elif max(color)<.08:k='mean'
            else:continue
            data[g][k].append(float(np.polyval(coef,y)))
        for g,values in data.items():
            for k in ['PaTOM','WNT']:
                v=values[k];assert 3<=len(v)<=8,(a,g,k,v)
                out[g,k,a]=np.array(v)
            if len(values['mean'])==2:
                means=sorted(np.mean(values[t]) for t in ['PaTOM','WNT'])
                medchecks.extend(np.abs(np.asarray(sorted(values['mean']))-means).tolist())
                if published_means is not None:
                    order=sorted(['PaTOM','WNT'],key=lambda t:np.mean(values[t]))
                    for medium,avg in zip(order,sorted(values['mean'])):published_means[g,medium,a]=avg
        precision.append(dict(drug=a,n_ticks=len(val),max_axis_resid=float(max(abs(np.polyval(coef,py)-val))),leave_tick_error=float(leave)))
    return out,precision,medchecks

def read():
    u,axis,err=extract()
    q=pd.read_csv('raw/pdo_counts.gz',sep='\t');meta=gzip.open('raw/GSE212014.soft.gz','rt').read()
    ids=[];names={}
    for block in meta.split('^SAMPLE = ')[1:]:
        title=re.search('!Sample_title = (.*)',block).group(1).strip()
        v=re.search(r'^(HO\d+)_(PATOM|WNT).*?_(?:P)?(\d+) \(biol rep (\d+)\)',title,re.I);assert v,title
        sample=re.search('!Sample_description = (.*)',block).group(1).strip()
        assert sample in q.columns,sample
        g,m,passage,rep=v.groups();names[sample]=(g,('WNT' if m.upper()=='WNT' else 'PaTOM'),int(passage),int(rep))
    x=cpm(q[list(names)].to_numpy().T)
    groups={}
    for key,v in zip(names.values(),x):groups.setdefault(key[:2],[]).append((key[2],v))
    rows=[];ref=[];rr=[];cover={}
    for g in IDS:
        for m in ['PaTOM','WNT']:
            passages=sorted(groups[g,m],key=lambda t:t[0]);a=np.stack([v for _,v in passages])
            y=[-u[g,m,drug] for drug in DRUGS]
            rows.append((g,m,a[0],a[1:].mean(0),np.array([v.mean() for v in y])))
            rr.append(y);ref.append(a);cover[g+'_'+m]=[n for n,_ in passages]
    return pack(rows,DRUGS,'PDO'),rr,ref,dict(axes=axis,passages=cover,black_means_matched=len(err),
           max_black_mean_error=float(max(err)) if err else None,replicate_counts=[list(map(len,v)) for v in rr])
if __name__=='__main__':
    d,r,x,j=read();dump('pdo_extract.json',j);print(j)

