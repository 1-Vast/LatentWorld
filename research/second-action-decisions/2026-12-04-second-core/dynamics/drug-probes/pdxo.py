"""Independent patient-derived organoid screen from Welm lab raw plate measurements."""
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import zipfile
import xml.etree.ElementTree as E

import numpy as np
from scipy.integrate import trapezoid

import run

DATA=Path('screen-prior'); URL='https://pmc-oa-opendata.s3.amazonaws.com/PMC8882468.2/NIHMS1771511-supplement-'


def rows(file,sheet):
    with zipfile.ZipFile(DATA/file) as f:
        assert f.testzip() is None
        ss=[''.join(n.itertext()) for n in E.fromstring(f.read('xl/sharedStrings.xml'))];root=E.fromstring(f.read(f'xl/worksheets/sheet{sheet}.xml'))
    result={}
    for row in root.findall('.//{*}sheetData/{*}row'):
        values={}
        for cell in row.findall('{*}c'):
            v=cell.find('{*}v')
            if v is not None and v.text is not None: values[re.match(r'[A-Z]+',cell.get('r'))[0]]=ss[int(v.text)] if cell.get('t')=='s' else v.text
        result[int(row.get('r'))]=values
    if file=='Supplemental_Tables.xlsx' and sheet==2:
        for m in root.findall('.//{*}mergeCell'):
            match=re.fullmatch(r'C(\d+):C(\d+)',m.get('ref',''))
            if match:
                start,end=map(int,match.groups())
                for i in range(start+1,end+1):result[i]['C']=result[start]['C']
    return result


def source():
    meta=rows('Supplemental_Tables.xlsx',2);clinical=rows('Supplemental_Tables.xlsx',1)
    patient={v['A'].strip().upper():v['C'].strip() for i,v in meta.items() if i>3 and v.get('A') and v.get('C')}
    subtype={v['B'].strip().upper():[v.get(k,'unknown').strip().lower() for k in 'EFG'] for i,v in clinical.items() if i>3 and v.get('B')}
    curves=defaultdict(list);stats=defaultdict(int); runs=defaultdict(set);parent={}
    for sheet in [1,2]:
        tab=rows('Source_files_drug_response_data.xlsx',sheet);names=tab[3];plates=tab[1];dose=next(k for k,v in names.items() if v=='uM');ref=[k for k,v in names.items() if v=='Day 0']; control=defaultdict(list); compounds=defaultdict(list)
        for k,v in names.items():
            if k not in plates or not plates[k].isdigit(): continue
            name=v.strip().lower();pl=plates[k]
            if name=='dmso':control[pl].append(k)
            else:compounds[(pl,name)].append(k)
        for i,entry in tab.items():
            if i<4 or 'A' not in entry or not entry.get('C','').upper().startswith('HCI'):continue
            label=entry['C'].strip().upper();sub=entry.get('D','/').strip();stats['raw_runs']+=1
            # Preserve individual derivatives and group by the explicitly identified original patient.
            original=re.fullmatch(r'(HCI-\d+)(?:\.E2)?',label)
            if original is None or original[1] not in patient:stats['unmapped_runs']+=1;continue
            model=label if sub in ('','/','-','0','n/a','N/A') else label+'_'+sub
            parent[model]=original[1]
            block=[tab[j] for j in range(i,i+8) if j in tab and dose in tab[j]]
            if len(block)!=8:stats['incomplete_dose_rows']+=1;continue
            doses=np.array([float(r[dose]) for r in block]);assert len(set(doses))==8 and min(doses)>0
            order=np.argsort(doses);ld=np.log10(doses[order]);d0=np.mean([float(r[k]) for k in ref for r in block if k in r and r[k] not in ('NA','#N/A')]);
            for (pl,drug),cs in compounds.items():
                if pl not in control or len(cs)!=4: continue
                try:
                    ctrl=np.mean([float(r[k]) for k in control[pl] for r in block]);y=np.array([np.mean([float(r[k]) for k in cs]) for r in block])
                except (KeyError,ValueError):stats['bad_plate_drug_curves']+=1;continue
                if min(y)<=0 or d0<=0 or ctrl<=d0:stats['nonpositive_or_nongrowing_control_curves']+=1;continue
                # GR_AOC from raw responses by trapezoidal integration on the measured log-dose grid.
                # Capping GR at 1 gives zero cytostatic efficacy to growth above the vehicle.
                loggr=np.log(y/d0)/np.log(ctrl/d0);effect=np.maximum(0,2-np.exp2(np.minimum(loggr,1)))
                area=float(trapezoid(effect[order],ld)/(ld[-1]-ld[0]))
                # NCI Drug Dictionary maps both labels to the same compound.
                entity='sapanisertib' if drug in ('ink 128','tak-228') else drug
                curves[(model,entity)].append(area);runs[model].add((sheet,i));stats['valid_raw_curves']+=1
    mods=sorted({m for m,k in curves});act=sorted({k for m,k in curves});choices={}
    for m in sorted(mods,key=run.key):choices.setdefault(patient[parent[m]],m)
    ids=sorted(choices,key=lambda x:run.key('pdxopatient'+x));ms=[choices[i] for i in ids];y=np.array([[np.mean(curves[(m,a)]) if (m,a) in curves else np.nan for a in act] for m in ms]);
    raw=np.asarray([subtype.get(parent[m],['unknown']*3) for m in ms]);x=np.column_stack([raw[:,j]==c for j in range(3) for c in np.unique(raw[:,j])]).astype(float);idx=np.arange(len(ids));folds=[(idx[idx%5!=j],idx[idx%5==j]) for j in range(5)]
    assert len(ids)>=12 and len(act)>=32,(len(ids),len(act));np.savez_compressed(DATA/'pdxo.npz',x=x,y=y,models=ms,ids=ids,actions=act,clinical=raw)
    detail=dict(cells='cultured breast patient-derived PDX organoids',patients=len(ids),models=len(ms),compounds=len(act),treatment_hours=96,measured_curves=int(np.isfinite(y).sum()),postfilters=dict(stats),dose_points=8,units='unitless positive area over GR over source log concentrations, trapezoid; larger better',
        domain='patient ER/PR/HER2 as shared input; one model (or derivative) per explicitly mapped patient',files={k:hashlib.sha256((DATA/k).read_bytes()).hexdigest() for k in ['Supplemental_Tables.xlsx','Source_files_drug_response_data.xlsx']})
    Path('pdxo-source.json').write_text(json.dumps(detail,indent=2));print(detail,flush=True)


def load(name):
    z=np.load(DATA/'pdxo.npz');ii=np.arange(len(z['ids']));return dict(y=z['y'],rep=None,x=z['x'],m=None,ids=z['ids'],stage=np.repeat('all',len(ii)),act=z['actions'],folds=[(ii[ii%5!=j],ii[ii%5==j]) for j in range(5)])


if __name__=='__main__':
    mode=sys.argv[1];run.read=load
    if mode=='prepare':source()
    if mode=='freeze':run.fit('pdxo',sys.argv[2]);
    if mode=='score':
        import score
        score.read=load;score.summarize('pdxo')
    if mode=='verify':
        import verify
        verify.run.read=load;Path('pdxo-verification.json').write_text(json.dumps(verify.verify('pdxo'),indent=2))
