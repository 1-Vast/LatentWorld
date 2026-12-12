"""Build arm arrays on the server from the raw positive reporter measurements."""
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import json
import re

import numpy as np
from scipy.io import loadmat

from sources import sha,write

HOME=Path('incoming/recurrence')
OUT=Path('incoming/fluorescence')
CYCLE={'natural':(3.,5.5),'low_frequency':(3.,11.),'high_frequency':(2.5,4.5),
       'long_duration':(8.,11.)}
SINGLE=('15uM_low_amplitude','5uM_high_amplitude')


def record(tracks,key,y,t,site,period=None,on=None,delay=None):
    assert y.ndim==3 and y.shape[1]==len(t) and t[0]==0 and np.all(np.diff(t)>0)
    assert np.allclose(np.diff(t),np.diff(t)[0],rtol=0,atol=1.e-5)
    valid=np.isfinite(y)&(y>0)
    ids=valid[:,0].all(-1)
    good=y[ids]
    remaining=np.isfinite(good)&(good>0)
    # No conditioning on peaks, track length or survival after the start.
    x=np.where(remaining,good,np.nan)
    z=np.log(x/x[:,:1])
    assert np.nanmax(abs(z[:,0]))==0 and (remaining.sum(0)>0).all()
    path=OUT/(key+'.npz')
    np.savez_compressed(path,y=z,t=t,site=np.asarray(site)[ids],x0=good[:,0])
    tracks[key]=dict(rows=len(y),initial=int(ids.sum()),frames=len(t),features=y.shape[2],
                     sites=len(set(site)),period=period,on=on,delay=delay,missing=int((~remaining).sum()),
                     least=int(remaining.sum(0).min()),sha256=sha(path))


def harton(tracks):
    z=ZipFile(next((HOME/'pulse').glob('*s010.zip')))
    assert z.testzip() is None
    for i,stem in [(1,'Full'),(2,'natural'),(2,'high')]:
        inner=next(v for v in z.namelist() if v.endswith(f'SDataEV{i}.zip'))
        with ZipFile(BytesIO(z.read(inner))) as archive:
            assert archive.testzip() is None
            file=next(v for v in archive.namelist() if stem in v and v.endswith('.mat'))
            data=loadmat(BytesIO(archive.read(file)),simplify_cells=True)
        assert data['channel_list'].tolist()==['RFP','YFP']
        tags=np.atleast_1d(data['treatment_list'])
        promoters=data['promoter_list'] if i==1 else ['Geminin']
        raw=data['raw_measurements' if i==1 else 'raw_measurements_geminin']
        if i==2:
            raw=[[raw]] if stem=='high' else [raw]
        for j,p in enumerate(promoters):
            for k,name in enumerate(tags):
                v=raw[j][k]
                y=np.stack([np.stack(r) for r in v]).transpose(0,2,1)
                assert y.shape==(len(v),len(data['times']),2)
                time=data['times']
                np.testing.assert_allclose(time,np.arange(len(time))/3,atol=1.e-5)
                if name in SINGLE:
                    # The two names pair the smaller amount with the word "high" and conversely.
                    continue
                on,period=CYCLE[name]
                # Store p53 (yellow) first, target reporter (red) second.
                record(tracks,p+'_'+name,y[:,:,::-1],time,np.zeros(len(y),int),period,on)


def ncs(tracks):
    for kind in ('p53','p21'):
        schedules={}
        for file in sorted((HOME/kind).glob('*.mat')):
            mt=re.fullmatch(r'NCS_?([\d.]+)h?_(\d+)',file.stem)
            delay,site=float(mt[1]),int(mt[2])
            d=loadmat(file,simplify_cells=True)['measurements_samplepts']
            raw=d['singleCellTraces']
            assert raw.ndim==2 and raw.shape[1]>=96 and site not in schedules.get(delay,{})
            schedules.setdefault(delay,{})[site]=raw[:,:96]
        for delay,tables in schedules.items():
            panel=np.concatenate(list(tables.values()))
            pos=np.concatenate([np.full(len(v),k) for k,v in tables.items()])
            record(tracks,kind+'-ncs-'+str(delay),panel[:,:,None],np.arange(96)/6,pos,delay=delay)


def resonance(tracks):
    raw=Path('incoming/resonance.zip')
    assert sha(raw)=='02124b8f9bf065badd9bc5c72ad95754a30dad0cf786d0d70a78791b085fd6f2'
    with ZipFile(raw) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if not name.endswith('h_AllCells.txt') or 'Figure3/' not in name:
                continue
            period=float(Path(name).name.split('h')[0].replace('_','.'))
            x=np.loadtxt(BytesIO(z.read(name)))
            assert x.shape[1] in (300,301)
            record(tracks,'period-'+str(period),x[:,:300,None],np.arange(300)/6,np.zeros(len(x),int),period)


def read(key):
    with np.load(OUT/(key+'.npz')) as d:
        return dict(d)


if __name__=='__main__':
    source=json.loads(Path('evidence/recurrence_sources.json').read_text())
    for path,r in source.items():
        assert sha(path)==r['sha256']
    tracks={}
    OUT.mkdir(exist_ok=True,parents=True)
    for gather in [harton,ncs,resonance]:
        gather(tracks)
        print(gather.__name__,len(tracks))
    assert len(tracks)==29
    write('evidence/pulse_roles.json',tracks)
