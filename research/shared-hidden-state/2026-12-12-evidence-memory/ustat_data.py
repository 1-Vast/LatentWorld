"""Four-stage study roles. Construct exogenous schedules without reading a fate or expression label."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from sources import sha,write

BASE=Path('official/research/baseline')
SMALL=BASE/'production/inputs/static.npz'
FILES=dict(N=BASE/'production/inputs/edges.npz',A=BASE/'drug/wells.npz',B=BASE/'drug/chains.npz')
NUCLEI=Path('/root/autodl-tmp/lcw_paired_tau_pilot/pretrain/GSE305370')
ACTIVATION=Path('incoming/activation/active.npz')
SEEDS=(61,419,2053)
SPLITS=('train','val','test')
LINE=('A549','K562','MCF7')


@dataclass
class Panel:
    name: str
    bags: list
    schedule: np.ndarray
    split: np.ndarray
    unit: np.ndarray
    block: np.ndarray
    origin: np.ndarray

    def means(self):
        return np.stack([[np.mean(b,axis=0,dtype=float) for b in rows] for rows in self.bags],1)


def action(hours,event=0,dose=0,fp=None,background=None):
    """The inactive reference has zero fingerprint and dose in the deposited archives."""
    h=np.asarray(hours,float)
    mode=np.broadcast_to(event,h.shape)
    strength=np.broadcast_to(dose,h.shape)
    is_active=mode!=0
    if not np.all((h>=0)&(strength>=0)&np.isin(mode,[0,1,2])):
        raise ValueError('only recorded natural, apply or continuation intervals')
    if fp is None:
        fp=np.zeros((len(h),128))
    if background is None:
        background=np.full(len(h),'natural')
    if not np.all(np.isin(background,['natural',*LINE])) or not np.all(is_active==(strength>0)):
        raise ValueError('background or exposure incompatible with this experiment')
    # Columns 0..7 persist in the nuisance clock fit. All models receive the same hours.
    return np.column_stack((np.log1p(h/24),np.eye(3)[mode],is_active,
                   *(background==k for k in LINE),np.log1p(strength*10)/4,fp/4)).astype('float32')


def schedule(f,i):
    if 'action_fp_x' not in f:
        assert not f['active'].any() and (f['event']==0).all()
        return action(f['elapsed_hours'][i])
    assert f['action_fp_mask'].all() and f['active'].all() and str(f['dose_unit'])=='uM'
    return action(f['elapsed_hours'][i],f['event'][i],f['intensity'][i],
                  f['action_fp_x'][i],f['background_id'][i])


def archived(key):
    with np.load(FILES[key]) as z:
        f=dict(z)
    np.testing.assert_array_equal(f['feature_names'],np.load(SMALL)['feature_names'])
    assert f['normalization_target_sum']==10000
    for source in ('source','target'):
        assert f[source+'_observed'].all() and f[source+'_valid'].all()
        assert f[source+'_x'].shape[1:]==(10,64)
    if key=='A':
        i=np.arange(len(f['split']))
        bags=[f['source_x'],f['target_x']]
        phases=[schedule(f,i)]
    else:
        i,j=(np.flatnonzero(f['step_index']==k) for k in (0,1))
        for label in ('trajectory_id','split','group_id','family_id','intensity'):
            np.testing.assert_array_equal(f[label][i],f[label][j])
        np.testing.assert_array_equal(f['target_id'][i],f['source_id'][j])
        np.testing.assert_array_equal(f['target_x'][i],f['source_x'][j])
        bags=[f['source_x'][i],f['target_x'][i],f['target_x'][j]]
        phases=[schedule(f,i),schedule(f,j)]
        if key=='B':
            assert (f['event'][i]==1).all() and (f['event'][j]==2).all()
            np.testing.assert_array_equal(f['action_fp_x'][i],f['action_fp_x'][j])
    unit=f['group_id' if key=='N' else 'family_id'][i]
    return Panel(key,bags,np.stack(phases,1),f['split'][i],unit,f['group_id'][i],f['source_id'][i])


def nested(x,token,n):
    order=np.random.default_rng(int(hashlib.sha256(('EM12/'+token).encode()).hexdigest()[:16],16)).permutation(len(x))
    return x[order[:n]] if n is not None else x


def nuclei(n=10):
    from scipy.sparse import load_npz
    genes=np.load(SMALL)['feature_names']
    groups={}
    for p in sorted(NUCLEI.glob('*-meta.npz')):
        with np.load(p) as z:
            assert z['selection'].item()=='first 192 archive rows'
            ids=z['gene'].tolist()
            assert all(ids.count(g)==1 for g in genes)
            unit=str(z['donor'].item())
            day=int(z['day'])
        data=load_npz(p.with_name(p.name.replace('meta','rna')))
        assert data.shape==(192,len(ids)) and data.data.min()>=0
        np.testing.assert_allclose(np.expm1(data.astype(float)).sum(1),1e4,rtol=1e-5)
        assert day not in groups.setdefault(unit,{})
        groups[unit][day]=data[:,[ids.index(g) for g in genes]].toarray()
    assert len(groups)==4 and sum(map(len,groups.values()))==15
    paths=[]
    for u,g in sorted(groups.items()):
        t=sorted(g)
        for i in range(len(t)-2):
            a,b,c=t[i:i+3]
            paths.append((u,nested(g[a],u+'/'+str(a),n),g[b],g[c],(b-a)*24,(c-b)*24))
    u,x,y,z,h1,h2=map(list,zip(*paths))
    u=np.array(u)
    return Panel('GSE305370',[x,y,z],np.stack([action(h1),action(h2)],1),
                 np.full(len(u),'test'),u,u,np.arange(len(u)))


def activation(n=10,fold=None):
    with np.load(ACTIVATION) as f:
        np.testing.assert_array_equal(f['panel'],np.load(SMALL)['feature_names'])
        donor,kind=np.where(f['eligible'])
        i=donor*2+kind
        batch=f['batch'][donor]
        k=f['fold'][donor]
        cells,offsets=f['cells'],f['offsets']
    split=np.full(len(i),'test',dtype='U5')
    if fold is not None:
        split=np.select([k==fold,k==(fold+1)%6],['test','val'],default='train')
    bags=[]
    for s in range(3):
        raw=[cells[offsets[j]:offsets[j+1]] for j in i*3+s]
        bags.append([nested(x,'CD4/'+str(a),n) for a,x in zip(i,raw)] if s==0 else raw)
    plans=np.stack([action(np.full(len(i),h)) for h in (24,80)],1)
    assert len(i)==170 and len(set(donor))==89
    return Panel('Sanger',bags,plans,split,donor,batch,i)


def verify():
    results={}
    tar={}
    for key,file in FILES.items():
        d=archived(key)
        with np.load(file) as f:
            tar[key]={t:(s,hashlib.sha256(x.tobytes()).hexdigest()) for t,s,x in zip(
                       f['target_id'],f['split'],f['target_x'])}
            assert len(tar[key])==len(f['target_id'])
        results[key]=dict(source=sha(file),counts={},schedule=d.schedule.shape)
        seen=set()
        for name in SPLITS:
            k=d.split==name
            ids=set(d.unit[k])
            src=set(d.origin[k])
            blocks=set(d.block[k])
            values={hashlib.sha256(x.tobytes()).hexdigest() for b in d.bags for x in b[k]}
            label=set(ids)|src|blocks|values
            assert not label&seen,(key,name,len(label&seen))
            seen|=label
            records=dict(paths=int(k.sum()),units=len(ids),independent_sources=len(src),blocks=len(blocks),
                         origin_values=len({v.tobytes() for v in d.bags[0][k]}),
                         suffixes=len({v.tobytes() for v in d.schedule[k,-1]}))
            results[key]['counts'][name]=records
        if len(d.bags)==3:
            prefix={}
            for a,b in d.schedule:
                assert prefix.setdefault(b.tobytes(),a.tobytes())==a.tobytes()
    assert all(tar['A'][t]==result for t,result in tar['B'].items())
    results['reused_A_in_B']=len(tar['B'])
    results['PBMC']=sha(SMALL)
    results['external_archive']={p.name:sha(p) for p in sorted(NUCLEI.glob('*.npz'))}
    g=nuclei()
    results['nuclei']=dict(donors=len(set(g.unit)),windows=len(g.unit))
    write('evidence/ustat_roles.json',results)
    print('verified',results['reused_A_in_B'],results['nuclei'])


if __name__=='__main__':
    verify()
