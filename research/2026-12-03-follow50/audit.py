from pathlib import Path
import hashlib
import json
import re
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text())
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()
def read_signatures(p):
    check=[]
    for line in p.read_text().splitlines():
        if not line.strip():continue
        sha,name=line.split(None,1);f=p.parent/name.strip().lstrip('*')
        if not f.is_file(): f=ROOT/name.strip().lstrip('*')
        assert f.is_file() and hashfile(f)==sha,(p,f)
        check.append(str(f.relative_to(ROOT)))
    return check
def loadrounds(file,key,first,last,move):
    rows=file[key]
    assert [r['round'] for r in rows]==list(range(first,last+1))
    assert all(np.isfinite(q[move]) and q[move]>0 for q in rows)
    return min(r[move] for r in rows)
def main():
    functional=read('functional/lock.json');m1=[]
    for name,c in functional.items():
        for key in ['open','direct']:
            m1.append(loadrounds(c[key],'trace',1,20,'prediction_change'))
    m2=[]
    for f in (ROOT/'transition').rglob('lock.json'):
        obj=json.loads(f.read_text())
        if isinstance(obj,dict) and 'rounds' in obj:m2.append(loadrounds(obj,'rounds',21,35,'movement'))
    m3=[]
    for f in (ROOT/'system').glob('*-*/lock.json'):
        c=json.loads(f.read_text());m3.append(loadrounds(c,'rounds',36,50,'change'))
        assert set(c['held']).isdisjoint(c['train'])
        z=np.load(f.parent/'dev_predictions.npz')['candidate']
        current=z[0]
        for j,r in enumerate(c['rounds'],1):
            movement=float(np.max(np.abs(z[j]-current)))
            assert abs(movement-r['change'])<1.e-7
            if r['accepted']:current=z[j]
        assert (f.parent/'full-37.pt').exists() and (f.parent/'full-89.pt').exists()
    tally=[int(x) for x in re.findall(r'(?m)^\|\s*(\d+)\s*\|',(ROOT/'ROUNDS.md').read_text())]
    assert tally==list(range(1,51)),tally
    assert len(m3)==6 and len(m2)>=6 and len(m1)==32
    t=read('transition/MANIFEST.json')
    for q in t['files']:
        p=ROOT/'transition'/q['file']
        assert p.stat().st_size==q['bytes'] and hashfile(p)==q['sha256'],p
    signatures={n:read_signatures(ROOT/n) for n in ('system/selection.sha256','functional/COMPLETE.sha256','external/sha256sums.txt')}
    rq=read('system/verification.json');assert rq['max_diff']<1e-6 and rq['raw_rows']==258
    assert rq['all']['open_full-37_restart']['n']==4
    check=read('external/visibility.json')
    assert all(v['functional_pred_max']==v['rna_trajectory_pred_max']==0 and v['positive_control_restart_max']>0 for v in check)
    counts=read('functional/verification.json');tc=read('transition/verification.json')
    assert tc['valid_new_rounds']==15 and tc['total_new_fit_comparisons']==255
    assert read('system/seventh.json')['results']['open_full_37_pred']['groups']==3
    assert all(v['train_max']<1e-6 and v['new_margin']>0 for v in read('system/identifiability.json'))
    links=0
    for f in [ROOT/'REPORT.md',ROOT/'ROUNDS.md',ROOT/'system/REPORT.md']:
        for raw in re.findall(r'\[[^\]]*\]\(([^)]+)\)',f.read_text()):
            if '://' in raw:continue
            p=(f.parent/raw.split('#')[0]).resolve()
            assert p==ROOT/'audit.json' or p.is_file(),(f,p)
            links+=1
    # Include the independent external audit; exclude only this generated root audit.
    allpaths=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p not in [ROOT/'audit.json',ROOT/'ARTIFACTS.sha256'])
    (ROOT/'ARTIFACTS.sha256').write_text(''.join(hashfile(p)+'  '+str(p.relative_to(ROOT))+'\n' for p in allpaths))
    result=dict(rounds=tally,unique_designs=len(tally),functional_development_traces=len(m1),transition_development_traces=len(m2),
      native_development_traces=len(m3),minimum_prediction_changes=[min(m1),min(m2),min(m3)],transition_manifest_files=len(t['files']),
      signatures={k:len(v) for k,v in signatures.items()},new_internal_links=links,payload_files=len(allpaths),
      payload_bytes=sum(p.stat().st_size for p in allpaths),manifest_sha256=hashfile(ROOT/'ARTIFACTS.sha256'),source_numbers=dict(functional_primary=counts['primary_metric_reconstructions'],functional_auxiliary=counts['support_metric_vectors_recomputed'],
      transition_metrics=tc['scalars'],native_metrics=rq['scalars'],native_raw_screen_rows=rq['raw_rows'],independent_workbook_rows=read('external/audit.json')['functional_source_rows']))
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rounds'},indent=2))
if __name__=='__main__':main()
