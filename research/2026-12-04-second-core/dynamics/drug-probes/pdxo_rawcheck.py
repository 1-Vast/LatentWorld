"""Second Excel reader and explicit per-drug dose integration for patient endpoint recalc."""
from collections import defaultdict
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,'/root/autodl-tmp/lcw_functional_branch30_20261203/deps')
from openpyxl import load_workbook

data=np.load('screen-prior/pdxo.npz');models=set(data['models']);curves=defaultdict(list);checked=0
w=load_workbook('screen-prior/Source_files_drug_response_data.xlsx',read_only=True,data_only=True)
for sheet in w:
    matrix=list(sheet.values);plates=matrix[0];head=matrix[2];start=[j for j,k in enumerate(head) if k=='Day 0'];dose=head.index('uM')
    for i,line in enumerate(matrix[3:],3):
        if not line[0] or not str(line[2]).startswith('HCI'):continue
        raw_label=str(line[2]).upper();sub=str(line[3] or '/').strip();
        if sub not in ('/','-','0','N/A','n/a'):raw_label+='_'+sub
        if raw_label not in models:
            # Excel numeric subline identifiers are recorded with equivalent decimals in raw XML.
            match=[m for m in models if m.startswith(str(line[2]).upper()+'_') and isinstance(line[3],(int,float)) and np.isclose(float(m.rsplit('_',1)[1]),float(line[3]))];
            if not match:continue
            raw_label=match[0]
        block=matrix[i:i+8];ls=np.log10([float(r[dose]) for r in block]);ordr=np.argsort(ls);baseline=np.mean([float(r[k]) for r in block for k in start if r[k] not in (None,'NA','#N/A')]);
        for plate in sorted(set(v for v in plates[dose+1:] if isinstance(v,(int,float)))):
            control=[j for j,v in enumerate(head) if j<len(plates) and plates[j]==plate and str(v).lower()=='dmso'];cols=[j for j,v in enumerate(head) if j<len(plates) and plates[j]==plate and v and str(v).lower()!='dmso'];
            try:ctrl=np.mean([float(r[j]) for r in block for j in control])
            except (ValueError,TypeError):continue
            if ctrl<=baseline or baseline<=0:continue
            for name in {str(head[j]).strip().lower() for j in cols}:
                sel=[j for j in cols if str(head[j]).strip().lower()==name];
                if len(sel)!=4:continue
                try:means=[sum(float(r[j]) for j in sel)/4 for r in block]
                except (ValueError,TypeError):continue
                if min(means)<=0:continue
                yy=[max(0.,2.-2**min(np.log2(v/baseline)/np.log2(ctrl/baseline),1.0)) for v in means];area=sum((ls[y]-ls[x])*(yy[x]+yy[y])/2 for x,y in zip(ordr[:-1],ordr[1:]))/(ls.max()-ls.min());entity={'ink 128':'sapanisertib','tak-228':'sapanisertib'}.get(name,name);curves[raw_label,entity].append(area)
                checked+=1
d=np.full_like(data['y'],np.nan)
for i,m in enumerate(data['models']):
    for j,a in enumerate(data['actions']):
        if (m,a) in curves:d[i,j]=np.mean(curves[m,a])
assert np.array_equal(np.isfinite(d),np.isfinite(data['y']));error=float(np.nanmax(abs(d-data['y'])));assert error<1e-10,error
result={'selected_model_drug_raw_curves':checked,'model_endpoint_pairs':int(np.isfinite(d).sum()),'max_abs_endpoint_difference':error,'source_model_ids_unique':len(set(data['models'])),'source_patient_ids_unique':len(set(data['ids']))};Path('pdxo-rawcheck.json').write_text(json.dumps(result,indent=2));print(result)
