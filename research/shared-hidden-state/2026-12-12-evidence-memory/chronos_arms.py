"""Raw measured trajectories. Denominators precede the first possible intervention."""
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from exposure_table import value_sheet
from sources import sha,write

ROOT=Path('incoming/chronos')
OUT=Path('incoming/assay_clocks')
DOSES=('5FU','Torin2','Doxorubicin','Paclitaxel','Alisertib')
DATES=('20220215','20220228','20221107')
FILES={'continuousTreatmentDf_raw.csv':'bc2f7fe28ea4e16c712a574bc075a00214342cf4e8224758e75304ea51d1bdd7',
       'intermittentTreatmentDf_oc3_raw.csv':'440e6ac8dd5c33b9f87dc4c6d1242d323a003c8b8da479ad104428c0a2fcf6ac',
       'intermittentTreatmentDf_oc4_raw.csv':'cf9fb2c117738f5bb03a3f587031373966691d40321506dab2e4aeef802e2473',
       'Ector.xlsx':'e050001f07ae3626b117bfd1d285e57a77205acf4aeba9b9b6d5bf60b391710b',
       'gutu/Raw_Data_Time_Matters.zip':'ccbe303fb1ec2d7c3fc5036d785843f02045688c735a19e5dfd3ac3020f139bb',
       'gutu/receipt.json':'8de63753862c8fc48ad2a71755d29f2e8f31fb39dc36f1b8cc286324a1f37295',
       'ector/receipt.json':'5490162a339ae6a0a0df5d3fd328a2bebe90a2220d313ffbc50ad80b403bb28c'}


def clock(date,line):
    if date=='20220215':
        return 25.5,40.5
    if date=='20220228':
        return (51. if line=='HCC1937' else 49.5),66.
    assert date=='20221107'
    return 48.,64.


def identify(label):
    phases=re.findall(r'(\d+)\s*h',label)
    assert len(phases)==1,label
    time=int(phases[0])
    if 'DMSO' in label:
        return time,'control',0.
    names=re.sub('[^a-z0-9]','',label.lower().replace('Fluorouracil','FU'))
    names=names.replace('fluorouracil','fu')
    drug,=[s for s in ('Alpelisib','Olaparib','Adavosertib',*DOSES) if s.lower() in names]
    (dose,unit),=re.findall(r'(\d+(?:\.\d+)?)\s*(µM|μM|nM|uM)',label)
    return time,drug,float(dose)*(.001 if unit=='nM' else 1.)


def sample(t,y,query,latest=None):
    valid=np.ones(len(t),bool) if latest is None else t<=latest
    assert np.all(np.isfinite(y[valid])) and np.all(y[valid]>0)
    t,v=t[valid],y[valid]
    assert np.all(np.diff(t)>0) and np.max(np.diff(t))<=3.01
    assert t[0]<=min(query) and max(query)<=t[-1]
    return np.stack([np.log(np.interp(query,t,x)) for x in v.T])


def plate(path,id,early,late):
    data=[]
    labels=None
    issue=[]
    displaced=0
    phases=(24,28,32,40,44,48)
    for key in ('CellNr','Conf'):
        sheet=key+'_'+str(id)
        table,form=value_sheet(path,sheet)
        ids=sorted(i for i,j in table if j==2 and type(table[i,j])==float)
        t=np.array([table[i,2] for i in ids])
        head=ids[0]-1
        assert table[head,2]=='Elapsed'
        columns={}
        for k in range(3,51):
            h=table[head,k]
            tm,name,amount=identify(h)
            if 'DOUBLE' in h:
                issue.append((tm,name))
            if (tm,name) in columns:
                assert 'SUM149PT' in path.name and id==2 and name=='control' and '(A4)' not in table[head,columns[tm,name][0]]
                continue
            columns[tm,name]=(k,amount)
        if labels is None:
            labels=columns
        else:
            assert columns==labels,path
        names=['control',*DOSES]
        if path.name.startswith('20221107'):
            names+=['Olaparib']
        col=np.array([[columns[p,k][0] for k in names] for p in phases])
        doses=np.array([[columns[p,k][1] for k in names] for p in phases])
        if key=='CellNr':
            displaced=sum(int((c-3)%8!=j) for row in col for c,j in zip(row,[0,1,2,4,5,7,3]))
        assert len(np.unique(col))==col.size
        np.testing.assert_allclose(doses,doses[:1].repeat(6,0),rtol=1.e-10,atol=0)
        assert not any((i,k) in form for i in ids for k in col.ravel())
        y=np.array([[table[i,k] for k in col.ravel()] for i in ids])
        # Both source interpolation frames precede even the earliest nominal onset.
        x=sample(t,y,[early-18,early-6],early-2)
        old=x.copy()
        replaced=y.copy()
        replaced[t>early-2]=np.nan
        np.testing.assert_array_equal(old,sample(t,replaced,[early-18,early-6],early-2))
        restart=sample(t,y,[late-10,late-4],late-1)
        x0=sample(t,y,[early,late,early+24,early+48,early+72,early+96])
        data.append(np.column_stack((x,restart,x0)).reshape(6,len(names),-1))
    out=np.stack(data,-1)
    z=np.stack([out[:3],out[3:]],1)
    return z,doses[0],sorted(set(issue)),displaced


def ector():
    source=json.loads((ROOT/'ector/receipt.json').read_text())
    with open('evidence/ector_manifest.csv',newline='') as f:
        registered={r['name']:r for r in csv.DictReader(f)}
    assert set(registered)==source.keys() and len(source)==27
    menus=[]
    extra=[]
    notes={}
    for name,v in sorted(source.items()):
        path=ROOT/'ector'/name
        assert sha(path)==v['sha256'] and int(registered[name]['size'])==path.stat().st_size==v['bytes']
        assert registered[name]['computed_md5']==v['md5']
        with ZipFile(path) as z:
            assert z.testzip() is None
        date,_,cell=path.stem.split('_',2)
        if date not in DATES:
            continue
        cell=cell.removesuffix('_2')
        t=clock(date,cell)
        for j in (1,2):
            y,dose,warning,changed=plate(path,j,*t)
            skip=[]
            if warning:
                assert warning==[(44,'5FU')] and j==2 and cell=='HCC38'
                skip=[1]
            if changed:
                assert cell=='SUM149PT' and j==2 and changed==12
            notes[path.stem+'_'+str(j)]=dict(reordered=changed,warning=warning,omitted=skip,recording_start=t)
            for k in range(3):
                if k in skip:
                    continue
                records=[cell,date,j,k,t]
                menus.append((*records,dose[:6],y[k,:,:6]))
                if len(dose)==7:
                    extra.append((*records,dose[[0,6]],y[k][:,[0,6]]))
    def save(name,values):
        line,date,board,phase,t,dose,y=map(np.array,zip(*values))
        np.savez_compressed(OUT/name,line=line,date=date,plate=board,phase=phase,clock=t,dose=dose,y=y)
        return dict(lines=len(set(line)),menus=len(line),shape=y.shape,by_date=dict(Counter(date)))
    assert len(menus)==47 and len(extra)==12
    return dict(main=save('early.npz',menus),aux=save('onset.npz',extra),notes=notes)


def withdrawal():
    result={}
    d=pd.read_csv(ROOT/'continuousTreatmentDf_raw.csv')
    assert (d.Confluence>0).all()
    lines=sorted(d.CellLine.unique())
    assert lines==['A2780s','OVCAR3','OVCAR4','TOV112d']
    records=[]
    for (s,freq,n,dose,r),g in d.groupby(['CellLine','CollectionFrequency','InitialCellNumber','DrugDose','ReplicateId']):
        g=g.sort_values('Time')
        assert g.WellId.nunique()==1 and len(g)==10 and g.Time.iloc[0]==0
        assert (np.diff(g.Time)>0).all()
        records.append((s,freq,n,dose,r,g.Time.to_numpy()/24,np.log(g.Confluence.to_numpy())))
    s,freq,n,a,r,t,x=map(np.array,zip(*records))
    assert len(t)==288
    np.savez_compressed(OUT/'constant.npz',line=s,frequency=freq,count=n,dose=a,rep=r,t=t,y=x)
    result['continuous']=dict(paths=len(t),shape=x.shape,groups=len(set(zip(s,freq))))
    records=[]
    for code in (3,4):
        d=pd.read_csv(ROOT/f'intermittentTreatmentDf_oc{code}_raw.csv')
        assert d.WellId.nunique()==36 and len(d)==684 and (d.Confluence>0).all()
        for (dose,cut,rep),g in d.groupby(['DMax','Delay','ReplicateId']):
            g=g.sort_values('Time')
            assert len(g)==19 and g.WellId.nunique()==1
            t=g.Time.to_numpy()/(24 if code==3 else 1.)
            assert t[0]==0 and (np.diff(t)>0).all()
            np.testing.assert_array_equal(g.DrugConcentration.to_numpy(),dose*(np.arange(len(t))<cut))
            valid=not (code==3 and cut==7 and dose==100 and rep==3)
            records.append((f'OVCAR{code}',dose,cut,rep,t,np.log(g.Confluence.to_numpy()),valid))
    line,a,cut,r,t,y,ok=map(np.array,zip(*records))
    assert set(cut)=={0,1,2,4,7,100} and ok.sum()==71
    assert (np.argmin(abs(t-12),axis=1)==11).all() and (np.abs(t[:,11]-12)<.1).all()
    np.savez_compressed(OUT/'withdraw.npz',line=line,dose=a,cut=cut,rep=r,t=t,y=y,ok=ok)
    result['withdrawal']=dict(paths=len(t),shape=y.shape,retained=int(ok.sum()),minimum=float(t[:,11].min()),
                               maximum=float(t[:,11].max()),units=2)
    return result


def gutu():
    with ZipFile(ROOT/'gutu/Raw_Data_Time_Matters.zip') as z:
        assert z.testzip() is None
        b=BytesIO(z.read('Data_toupload/Fig4_5/271122_ToD_Complete.xlsx'))
    raw,_=value_sheet(b,'281122_HI_ToD')
    source={raw[i,1]:i for i in range(3,99)}
    d=[]
    for name,rows in [('5FU','BC'),('Cisplatin','DE'),('Doxorubicin','FG')]:
        frame,_=value_sheet(b,name)
        t=np.array([frame[k,1] for k in range(2,142)])
        np.testing.assert_array_equal(t,np.arange(1,141))
        groups=[]
        for line in rows:
            labels={v:j for (i,j),v in frame.items() if i==1}
            table=[]
            for col in range(2,12):
                key=line+str(col).zfill(2)
                x=np.array([frame[i,labels[key]] for i in range(2,142)])
                other=np.array([raw[source[key],j] for j in range(2,142)])
                np.testing.assert_allclose(x,other,rtol=1.e-7,atol=1.e-6)
                table.append(x)
            groups.append(table)
        d.append(groups)
    observed=np.array(d)
    assert observed.shape==(3,2,10,140) and np.isfinite(observed).all() and (observed>0).all()
    np.savez_compressed(OUT/'gutu.npz',t=t,y=np.log(observed),onset=np.arange(24,52,3))
    return dict(shape=observed.shape,source='Fig4_5/271122_ToD_Complete.xlsx',units=1)


if __name__=='__main__':
    for k,digest in FILES.items():
        assert sha(ROOT/k)==digest,k
    OUT.mkdir(exist_ok=True,parents=True)
    result=dict(inputs=FILES)
    for f in (ector,withdrawal,gutu):
        result[f.__name__]=f()
        print(f.__name__,'checked',flush=True)
    result['outputs']={f.name:sha(f) for f in sorted(OUT.glob('*.npz'))}
    write('evidence/chronos_roles.json',result)
