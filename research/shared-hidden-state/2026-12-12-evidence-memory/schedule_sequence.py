"""Figure 6 aggregate confluence. Only the standard library and NumPy are required."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from string import ascii_uppercase
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np


SOURCE = Path('incoming/function/schedule.xlsx')
SHA = 'b80f3c8a106a6df9623b3c54d522ac3d60c0d34cc633452d1f32a9e9354a9589'
OUT = Path('studies/sequence')
LINES = ('MiaPaCa2', 'HPAF')
ACTIONS = np.array(['pp242', 'AS703026', 'LY29004', 'GDC'])
CUT = 12  # two-hour grid


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    path = Path('evidence', 'sequence_'+name+'.csv')
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load():
    assert sha(SOURCE)==SHA
    with ZipFile(SOURCE) as book:
        assert book.testzip() is None
        strings = [''.join(t.itertext()) for t in ET.fromstring(book.read('xl/sharedStrings.xml'))]

        def sheet(number):
            root = ET.fromstring(book.read(f'xl/worksheets/sheet{number}.xml'))
            cells = {}
            for cell in root.findall('{*}sheetData/{*}row/{*}c'):
                value = cell.findtext('{*}v')
                if value is not None:
                    cells[cell.get('r')] = strings[int(value)] if cell.get('t')=='s' else value
            return cells

        b, c = sheet(16), sheet(17)

    def block(cells, columns, expected, hours):
        def key(s):
            return re.sub('[^a-z0-9]', '', s.lower().replace('µ','u').replace('μ','u'))
        # The second clock has numbers in M3:M74 and no M2 label.
        header = [cells.get(k+'2', '') for k in columns]
        wanted = ([''] + expected[1:]) if columns[0]=='M' else expected
        assert list(map(key, header))==list(map(key, wanted)), header
        clock, *values = np.array([[cells[k+str(i)] for i in range(3, 4+hours//2)]
                                   for k in columns], dtype=float)
        np.testing.assert_array_equal(clock, np.arange(0, hours+1, 2))
        y = np.array(values)
        assert np.isfinite(y).all() and y.min()>=0 and 1<y.max()<=100
        return y/100

    assert (b['A1'].strip(), b['M1'].strip())==LINES
    prefix = 'PUH71 (1uM,24hrs)>'
    header = ['time (h)', 'Vehicle', prefix+'Media'] + [prefix+k for k in ACTIONS]
    header += ['Media (24hrs)>'+k for k in ACTIONS]
    panels = []
    for offset in (0,12):
        y = block(b, ascii_uppercase[offset:offset+11], header, 142)
        panels.append(np.stack((y[[0,6,7,8,9]], y[1:6])))
    order = ['time (h)', 'Vehicle (V)', 'V->Tb', 'PU->V', 'PU->Tb', 'Tb->PU',
             'Tb->V', 'V->LY', 'LY->V', 'PU->LY', 'LY->PU']
    return np.stack(panels), block(c, 'BCDEFGHIJKL', order, 120)


def transition(p, q):
    """Least moved mass, parameterized by the intercept and retention slope."""
    a = np.divide(q-p, 1-p, out=np.zeros_like(q), where=q>p)
    b = np.divide(p-q, p, out=np.zeros_like(q), where=q<p)
    r = 1-a-b
    np.testing.assert_allclose(a+r*p, q, atol=1e-12, rtol=0)
    assert (r>=-1e-12).all()
    return a, r


def prefix(source, start):
    a, r = transition(source[:,:-1], source[:,1:])
    path = np.empty_like(source)
    path[:,0] = start
    for j in range(a.shape[1]):
        path[:,j+1] = a[:,j]+r[:,j]*path[:,j]
    return path


def change(y):
    return y-y[...,:1]


def coordinate(source, query):
    direction = source[1]-source[0]
    energy = direction@direction
    if energy<1e-16:
        return np.full(len(query), .5)
    return np.clip((query-source[0])@direction/energy, 0., 1.)


def state(x, w):
    return np.stack((1-w,w), 1)[:,:,None]*np.stack((1-x,x), 1)[:,None,:]


def advance(z, curves, direct):
    """Two reference components, each with vacant and covered mass."""
    mass, covered = z.sum(2), z[:,:,1].copy()
    if direct:
        a,r = transition(curves[:,:1], curves)
        return mass@a + covered@r
    a,r = transition(curves[:,:-1], curves[:,1:])
    exact = mass@curves[:,1:] + (covered-mass*curves[:,0])@np.cumprod(r, axis=1)
    out = [covered.sum(1)]
    for j in range(a.shape[1]):
        covered = mass*a[:,j]+covered*r[:,j]
        assert (covered>=-1.e-12).all() and (covered<=mass+1.e-12).all()
        out.append(covered.sum(1))
    y = np.stack(out, 1)
    np.testing.assert_allclose(y[:,1:], exact, atol=1.e-12, rtol=0)
    return y


def branches(z, curves, direct=False):
    stream = io.BytesIO()
    np.save(stream, z, allow_pickle=False)
    frozen = stream.getvalue()
    digest = hashlib.sha256(frozen).digest()
    def replay(k):
        restored = np.load(io.BytesIO(frozen), allow_pickle=False)
        y = advance(restored, curves[:,k], direct)
        np.testing.assert_array_equal(restored,z)
        return y
    ids = range(curves.shape[1])
    results = [replay(k) for k in ids]
    for k in reversed(ids):
        np.testing.assert_array_equal(replay(k),results[k])
    assert hashlib.sha256(stream.getvalue()).digest()==digest
    return np.stack(results,1)


def interaction(y):
    d = change(y)
    history = d[1]-d[0]
    return history[1:]-history[:1]


def predict(source, target, budget):
    controls = source[:,0,:CUT+1]
    query = (prefix(controls,target[:,0,0].mean()) if budget=='blind'
             else target[:,0,:CUT+1].copy())
    x = query[:,-1]
    w = coordinate(change(controls),change(query))
    z = state(x,w)
    bank = source[:,:,CUT:]
    flow = branches(z,bank)
    saved = dict(prefix=query, weights=w, state=z, flow=flow)
    if budget=='library':
        vv, pv = target[:,0,CUT:]
        vk = target[0,1:,CUT:]
        base = pv+change(vk)-change(vv)
        out = dict(additive=base, source_interaction=base+interaction(bank),
                   transfer=base+interaction(flow), last_action=vk)
        if (vv>0).all():
            out['proportional'] = pv*vk/vv
        return {k:np.clip(v[None],0.,1.) for k,v in out.items()}, saved

    level = coordinate(controls[:, -1:],query[:, -1:])
    constant = x[:,None,None]
    out = dict(transfer=flow, direct=branches(z,bank,True),
               aligned=constant+change(bank), source=bank,
               common=np.broadcast_to(bank.mean(0),bank.shape),
               last_action=np.broadcast_to(bank[0],bank.shape),
               persistence=np.broadcast_to(constant,bank.shape))
    for k,v in dict(level=level, label=np.array([0.,1.]), clear=np.zeros(2), swap=w[::-1]).items():
        out[k] = branches(state(x,v),bank)
    return {k:np.clip(v[:,1:],0.,1.) for k,v in out.items()}, saved


def masked_fit(source, target, budget):
    visible = np.zeros(target.shape, bool)
    visible[:,0,:1 if budget=='blind' else CUT+1] = True
    if budget=='library':
        visible[0] = visible[:,0] = True
    assert not visible[1,1:].any()
    out, saved = predict(source,np.where(visible,target,np.nan),budget)
    alternate, back = predict(source,np.where(visible,target,.317),budget)
    for a,b in ((out,alternate),(saved,back)):
        for key,y in a.items():
            assert np.isfinite(y).all()
            np.testing.assert_array_equal(y,b[key])
    return out, dict(saved, mask=visible, **{'pred_'+k:y for k,y in out.items()})


def rms(x):
    return float(np.sqrt(np.mean(x*x))*100)


def gaps(x):
    i,j = np.triu_indices(4,1)
    return x[...,i]-x[...,j]


def selected(y):
    return np.isclose(y,y.min(1,keepdims=True),rtol=0,atol=1e-12)


def scores(line, budget, key, pred, real, common):
    err = pred-real
    for hour in (48,120,142):
        k = hour//2-CUT
        y = real[:,:,k]
        pick = selected(pred[:,:,k])
        regret = (pick*y).sum(1)/pick.sum(1)-y.min(1)
        d = change(err)[:,:,k]
        q = np.mean(err[:,:,:k+1]**2,axis=(0,1))
        row = dict(line=line,budget=budget,model=key,hour=hour,
            level_rmse=rms(err[:,:,k]), change_rmse=rms(d), suffix_gap_rmse=rms(gaps(d)),
            path_rmse=100*np.sqrt((q[1:]+q[:-1]).mean()/2),
            history_rmse=rms(d[1]-d[0]) if len(d)==2 else '',
            double_rmse=rms(gaps(d[1]-d[0])) if len(d)==2 else '',
            regret=100*regret.mean(), changed_common=(pick!=selected(common[:,:,k])).any(1).sum())
        for j,h in enumerate(('V','P')):
            idx = j+len(d)-2
            row[h+'_pick'] = '|'.join(ACTIONS[pick[idx]]) if idx>=0 else ''
            row[h+'_regret'] = 100*regret[idx] if idx>=0 else ''
        yield row


def probes(line, panel):
    # Pre-switch contrasts compare groups carrying the same nominal history.
    y = panel[:,1:]
    first = y[:,:,:CUT]-panel[:,:1,:CUT]
    for hour in (24,48,120,142):
        k = hour//2
        levels = y[:,:,k]
        gaps_now = gaps(levels)
        best = selected(levels)
        yield dict(line=line,hour=hour,pre_same_history_rms=rms(first),
             pre_double_rms=rms(gaps((first[1]-first[0]).T)),
             double_rms=rms(gaps_now[1]-gaps_now[0]),
             post_cut_double_rms=rms(gaps(levels[1]-levels[0]-y[1,:,CUT]+y[0,:,CUT])),
             opposite_pairs=int((gaps_now[0]*gaps_now[1]<0).sum()),
             V_best='|'.join(ACTIONS[best[0]]), P_best='|'.join(ACTIONS[best[1]]))


def orders(y):
    vv, vt, pv, pt, tp, tv, vl, lv, pl, lp = y
    pk = np.stack((pt,pl))
    kp = np.stack((tp,lp))
    vk = np.stack((vt,vl))
    kv = np.stack((tv,lv))
    raw = pk-kp
    forward = pk-pv-vk+vv
    c = raw-pv-vk+kv
    pre = np.stack((pk-pv, kp-kv, vk-vv),1)
    np.savez(OUT/'order.npz',observed=y,raw=raw,forward=forward,lower=c,upper=c+1,
             common_difference=c[0]-c[1],same_history=pre)
    for hour in (24,48,120):
        i = hour//2
        relative = 100*(c[0,i]-c[1,i])
        for j,k in enumerate(('Tb','LY')):
            low = 100*c[j,i]
            yield dict(agent=k,hour=hour,raw=100*raw[j,i],
                raw_change=100*(raw[j,i]-raw[j,CUT]),forward=100*forward[j,i],
                lower=low,upper=low+100,sign='positive' if low>1e-10 else
                ('negative' if low+100< -1e-10 else 'unresolved'),
                common_Tb_minus_LY=relative,separate_lower=relative-100,separate_upper=relative+100,
                pre_PK_PV_rms=rms(pre[j,0,:CUT]),pre_KP_KV_rms=rms(pre[j,1,:CUT]),
                pre_VK_VV_rms=rms(pre[j,2,:CUT]),cut_same_history_rms=rms(pre[j,:,CUT]))


def duplicates(panels, order):
    # Compare on the intersecting clock, retaining column identities in this audit.
    y = np.concatenate((panels.reshape(-1,72)[:,:61],order))
    names = [line+'_'+h+'_'+k for line in LINES for h in ('V','P') for k in ('V',*ACTIONS)]
    names += ['6c_'+k for k in ('VV','VTb','PV','PTb','TbP','TbV','VLY','LYV','PLY','LYP')]
    i,j = np.triu_indices(len(y),1)
    result = {}
    for n in (CUT+1,61):
        same = np.all(y[i,:n]==y[j,:n],axis=1)
        result[str(2*(n-1))+'h'] = [[names[a],names[b]] for a,b in zip(i[same],j[same])]
    return result


def main():
    panels, order = load()
    OUT.mkdir(exist_ok=False,parents=True)
    np.savez(OUT/'inputs.npz',confluence=panels,lines=LINES,suffixes=ACTIONS,
             hours=np.arange(0,143,2),order_hours=np.arange(0,121,2))
    rows, diag, cuts = [], [], {}
    for j,line in enumerate(LINES):
        source, target = panels[1-j], panels[j]
        for budget in ('blind','prefix','library'):
            pred, saved = masked_fit(source,target,budget)
            if budget!='library':
                cuts[line+'_'+budget] = dict(weights_V_P=saved['weights'].tolist(),
                    reference_rmse=rms(saved['prefix'][:,-1]-target[:,0,CUT]),
                    branch_rmse=rms(saved['prefix'][:,-1:]-target[:,1:,CUT]),
                    swap_distance=rms(pred['swap']-pred['transfer']))
            np.savez(OUT/f'{line}_{budget}.npz',**saved)
            real = target[:,1:,CUT:]
            if budget=='library':
                real = real[1:]
            baseline = pred['last_action' if budget=='library' else 'common']
            for key, value in pred.items():
                assert value.shape==real.shape
                rows.extend(scores(line,budget,key,value,real,baseline))
        diag.extend(probes(line,target))
    write_csv('scores',rows)
    write_csv('probes',diag)
    write_csv('order',list(orders(order)))
    index = ''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.glob('*.npz')))
    (OUT/'sealed.sha256').write_text(index,encoding='utf-8')
    hashes = {p.name:sha(p) for p in (SOURCE,Path(__file__),Path('evidence/sequence-plan.md'),
                                     OUT/'sealed.sha256')}
    report = dict(input_sha256=hashes,lines=LINES,clock_hours=[0,24,48,120,142],
                  figure6b=list(panels.shape),figure6c=list(order.shape),missing='V->PU',
                  identical_through=duplicates(panels,order),cut_checks=cuts,
                  unit='condition mean',archive_units='fraction',summary_units='percentage points',
                  checks=['CRC','clocks','headers','closed form','branch replay','outcome masking'])
    Path('evidence/sequence_checked.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
