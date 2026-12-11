"""Genuine patient pretreatment RNA, external perturbation signatures and independent ex vivo endpoints."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import sys
import gzip
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize.rdMolStandardize import ChargeParent
sys.path.insert(0,'/root/autodl-tmp/lcw_functional_branch30_20261203/deps')
from openpyxl import load_workbook

BASE=Path('/root/autodl-tmp/lcw_menu50_20261203.uE2PHH')
SCI=Path('/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE')
CHEM=Path('/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug/chemistry.json')

def tokens(name):
    return {re.sub('[^a-z0-9]','',s.lower()) for s in re.split(r'[()]',str(name)) if s.strip()}

def sheet(f,k):
    w=load_workbook('source-'+f,read_only=True,data_only=True)
    it=w.worksheets[k].values;next(it);col=next(it);return pd.DataFrame(it,columns=col).dropna(how='all')

def reference():
    r=np.load(SCI/'sci-wells-2048.npz');chem=json.loads(CHEM.read_text())
    la=r['labels'];mask=(la[:,3]=='24.0')&(la[:,5]=='1000.0')&(r['source_id']>=0)
    src=r['source'][r['source_id'][mask]];delta=r['mean'][mask]-src;L=la[mask];genes=r['genes'][r['observed']];syms=r['symbols'][r['observed']]
    alias=defaultdict(set);ref={}
    for a in chem:
        k=a['key'];sel=L[:,4]==a['sciplex']
        # The author's row names the active HQPA, the linked chemical structure its distinct prodrug.
        if k=='GBJVVSCPOBPEIT-UHFFFAOYSA-N':continue
        if not sel.any():continue
        ds=[];ct=[];ctrep=[]
        for c in ['K562','A549','MCF7']:
            ix=sel&(L[:,0]==c);reps=sorted(set(L[ix,1]))
            if len(reps)!=2:break
            ds.append([delta[ix&(L[:,1]==rep)][:,r['observed']].mean(0) for rep in reps])
            ct.append([src[ix&(L[:,1]==rep)][:,r['observed']].mean(0) for rep in reps]);ctrep.append(len(reps))
        if len(ds)!=3:continue
        m=ChargeParent(Chem.MolFromSmiles(a['smiles']));assert Chem.MolToInchiKey(m)==k
        fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512,includeChirality=True).GetFingerprintAsNumPy(m)
        for nm in [a['sciplex']]+a['prism_names']:
            for u in tokens(nm):alias[u].add(k)
        ref[k]=(a['sciplex'],np.array(ds),np.array(ct),MurckoScaffoldSmiles(mol=m) or 'acyclic',fp)
    return ref,alias,genes,syms

def match_names(names,alias):
    result={}
    for a in names:
        keys=set()
        if not isinstance(a,str) or '|' in a:continue
        for t in tokens(a):keys.update(alias[t])
        if len(keys)==1:result[a]=keys.pop()
    # Two different public names of the same parent can otherwise count the same drug twice.
    return result

def tuple_panel(name,ref,genes,syms,Y,X,ids,patients,meta):
    keys=sorted(set(Y.columns)&set(ref));ordered=[k for k in keys if np.isfinite(Y[k]).sum()>=3];xi=X.index.intersection(genes);take=np.isin(genes,xi)
    # One study sample per patient. Censor by measurement availability, then choose a reproducible identifier.
    samples=[]
    for pat in sorted(set(patients.values())):
        valid=[i for i in ids if patients.get(i)==pat and i in X.columns and i in Y.index and np.isfinite(Y.loc[i,ordered]).sum()>=3]
        if valid:samples.append(sorted(valid,key=lambda s:hashlib.sha256(str(s).encode()).hexdigest())[0])
    a=[ref[k] for k in ordered]
    arrays={'x':X.loc[genes[take],samples].values.T,'y':Y.loc[samples,ordered].values,'id':np.array([patients[s] for s in samples]).astype(str),'sample':np.asarray(samples),'drug':np.array(ordered),'name':np.array([v[0] for v in a]),'ref':np.array([v[1] for v in a])[:,:,:,take],'ctl':np.array([v[2] for v in a])[:,:,:,take],'scaf':np.array([v[3] for v in a]),'fp':np.array([v[4] for v in a]),'genes':genes[take],'symbols':syms[take]}
    assert np.isfinite(arrays['x']).all() and len(set(arrays['id']))==len(samples)
    np.savez_compressed(name+'.npz',**arrays)
    return {**meta,'patients':len(samples),'drugs':len(ordered),'scaffolds':len(set(arrays['scaf'])),'scored_pairs':int(np.isfinite(arrays['y']).sum()),'genes':int(take.sum()),'drug_names':list(arrays['name'])}

def tupro(ref,alias,genes,syms):
    clinical=sheet('4_ESM.xlsx',0);patient=dict(zip(clinical.SampleID,clinical.PatientID))
    w=sheet('12_ESM.xlsx',1);w=w[w.Drug.notna()].copy();w['value']=pd.to_numeric(w.Fraction_AML_blasts,errors='coerce')
    w['dose']=pd.to_numeric(w.Concentration,errors='coerce');base=w[w.Drug.eq('DMSO')].groupby('SampleID').value.mean()
    w=w[w.dose.eq(1)].copy();names=match_names(w.Drug.unique(),alias);w['key']=w.Drug.map(names);w=w[w.key.notna()];z=w.groupby(['SampleID','key']).value.agg(['mean','count']).reset_index();z['ut']=1.-z['mean']/z.SampleID.map(base)
    good=z[(z['count']>=2)&z.SampleID.map(base).ge(.05)];y=good.pivot(index='SampleID',columns='key',values='ut')
    x=pd.read_csv('source-7_ESM.csv',header=1);x=x[x.gene_id.isin(genes)].drop_duplicates('gene_id').set_index('gene_id')
    cols=[c for c in x if c in patient];x=x[cols].apply(pd.to_numeric,errors='coerce').dropna()
    info={'primary':'24h at 1 uM, 1 minus treated over vehicle fractions of AML blasts','source_wells_at_1uM':len(w),'matched_medicines':names,'samples_with_bulk_rna_and_function':len(set(y.index)&set(x.columns))}
    return tuple_panel('tupro',ref,genes,syms,y,x,x.columns,patient,info)

def beat(ref,alias,genes,syms):
    d=pd.read_csv(BASE/'beat-auc.tsv',sep='\t')
    d=d[(d.paper_inclusion==True)&d.type.eq('single-agent')].dropna(subset=['dbgap_rnaseq_sample','dbgap_subject_id','auc'])
    span=d.groupby(['min_conc','max_conc']).size().idxmax()
    d=d[d.min_conc.eq(span[0])&d.max_conc.eq(span[1])].copy()
    names=match_names(d.inhibitor.unique(),alias);d['key']=d.inhibitor.map(names);d=d[d.key.notna()]
    patient=dict(zip(d.dbgap_rnaseq_sample,d.dbgap_subject_id.astype(str)))
    y=-d.pivot_table(index='dbgap_rnaseq_sample',columns='key',values='auc',aggfunc='mean')
    keep=set(genes);rows=[]
    with gzip.open(BASE/'beat-rna-remote.gz','rt') as f:
        hdr=next(f).rstrip().split('\t');sel=np.array([i for i,v in enumerate(hdr) if v in y.index])
        for line in f:
            first,_,rest=line.partition('\t')
            if first.split('.')[0] not in keep:continue
            values=line.rstrip().split('\t')
            rows.append([first.split('.')[0]]+[float(values[j]) for j in sel])
    x=pd.DataFrame(rows,columns=['gene']+[hdr[j] for j in sel]).drop_duplicates('gene').set_index('gene')
    return tuple_panel('beat',ref,genes,syms,y,x,x.columns,patient,{'assay':'negative author AUC, 72h','concentration_span_uM':[float(h) for h in span],'matched_medicines':names})

if __name__=='__main__':
    ref,alias,g,s=reference()
    res={'tupro':tupro(ref,alias,g,s),'beat':beat(ref,alias,g,s),'signature':{'genes':len(g),'drugs_with_three_lines_two_reps':len(ref),'h':24,'dose_uM':1}}
    Path('panels.json').write_text(json.dumps(res,indent=2));print([(k,v.get('patients'),v.get('drugs')) for k,v in res.items()])

