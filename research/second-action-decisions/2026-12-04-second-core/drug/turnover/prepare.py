"""Derive observed ancestor and descendant counts from published intervention lineage data."""
from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np

sys.path.insert(0,'/root/autodl-tmp/lcw_functional_branch30_20261203/deps')
from openpyxl import load_workbook

GRID=np.arange(0,73,12)
CONDITIONS={'A5':'lap-control','B6':'lap-25','C5':'lap-50','D5':'lap-250','A3':'gem-control','C3':'gem-5','C4':'gem-10','D3':'gem-30'}


def au():
    root=next(Path('thmm').glob('tHMM-*'));sys.path.insert(0,str(root.resolve()))
    from lineage.LineageInputOutput import import_exp_data
    meta=json.loads(Path('thmm-tree.json').read_text())
    src={v['path']:v.get('sha') for v in meta['tree']};rows=[];checks=[];no_children=0
    for file in sorted((root/'lineage/data/LineageData').glob('AU00*01_*.xlsx')):
        m=re.match(r'(AU00[678])01_([A-D][1-6])_',file.name)
        if m is None or m[2] not in CONDITIONS:continue
        blob=file.read_bytes();assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==src[str(file.relative_to(root))]
        lin=import_exp_data(str(file));cnt=0;dropped=0
        for j,f in enumerate(lin):
            f=sorted(f,key=lambda c:c.gen); ids={c:i for i,c in enumerate(f)}
            cells=[];early_censor=1e6
            for c in f:
                par=ids[c.parent] if c.parent is not None else -1
                t=cells[par][1] if par>=0 else 0.
                obs=np.array(c.obs);g1,g2=obs[2:4];e=t+np.nansum(obs[2:4]);div=c.left is not None;dead=obs[0]==0 or obs[1]==0
                if not div and not dead:
                    early_censor=min(early_censor,e);no_children+=int(obs[1]==1)
                cells.append([t,e,par,div,dead])
            # Tracks ending at the acquisition boundary are usable before that boundary.
            active=[];parent=np.array([x[2] for x in cells])
            for tt in GRID:
                if tt>=early_censor-1e-9:active.append(None);continue
                active.append([i for i,(s,e,_,__,___) in enumerate(cells) if s<=tt<e])
            pairs={}
            for t0 in range(0,5):
                origin=active[t0]
                for t1 in range(t0+1,min(t0+3,7)):
                    fut=active[t1]
                    if origin is None or fut is None:continue
                    a={n:0 for n in origin}
                    for cell in fut:
                        while cell not in a and cell>=0:cell=parent[cell]
                        assert cell>=0
                        a[cell]+=1
                    pairs[f'{t0}-{t1}']=list(a.values())
            if pairs:rows.append(dict(unit=file.stem+'#'+str(j),batch=m[1],condition=CONDITIONS[m[2]],study='AU565',counts=[None if aa is None else len(aa) for aa in active],pairs=pairs));cnt+=1
            else:dropped+=1
        checks.append([file.name,len(lin),cnt,dropped])
    return rows,{'workbooks':len(checks),'verified_files':checks,'untracked_divisions_without_children':no_children,'git':meta['sha']}


def hct():
    file=Path('5_ESM.xlsx');w=load_workbook(file,read_only=True,data_only=True)
    L=np.array(list(w['Lineage'].values),int); signals=np.array(list(w['p53'].values),float);death=np.array(list(w['Apoptosis'].values),int)
    assert not np.any((signals>=0)&(L<=0))
    missing_signal=int(np.sum((signals<0)&(L>0)))
    # Rows in the same pre-dose tree belong to one biological family.
    parent=np.arange(len(L))
    def root(j):
        while parent[j]!=j:j=parent[j]
        return j
    for col in L[:,:98].T:
        for x in np.unique(col[col>0]):
            members=np.flatnonzero(col==x);a=root(members[0])
            for k in members[1:]:parent[root(k)]=a
    batchroot=np.array([root(k) for k in range(len(L))]);anchors=97+2*GRID;out=[];dropped=0;bad=0
    lab=np.flatnonzero(np.any(L[:,97:]>0,axis=1)&(L[:,97]==0));updates=np.sum(np.max(L[:,97:],axis=1)==0)
    for family in np.unique(batchroot):
        ix=np.flatnonzero(batchroot==family)
        if not np.any(L[ix,97]>0):continue
        censor=243
        for rr in ix:
            pos=np.where(L[rr]>0)[0]
            if len(pos) and 97<=pos[-1]<241 and not death[rr,max(0,pos[-1]-2):min(pos[-1]+4,243)].any():
                censor=min(censor,pos[-1]+1)
        active=[set(L[ix,j])-{0} for j in anchors];pairs={}
        for s in range(0,5):
            for e in range(s+1,min(s+3,7)):
                aa={x:0 for x in active[s]};missing=False
                if anchors[e]>=censor:continue
                for f in active[e]:
                    old=set(L[ix[L[ix,anchors[e]]==f],anchors[s]])-{0}
                    if len(old)!=1:missing=True;break
                    aa[old.pop()]+=1
                if not missing:pairs[f'{s}-{e}']=list(aa.values())
        if len(pairs)<10:bad+=1
        if pairs:out.append(dict(unit='HCT#'+str(family),batch='original-movie',condition='cisplatin-12.5',study='HCT116',counts=[len(v) if j<censor else None for j,v in zip(anchors,active)],pairs=pairs))
        else:dropped+=1
    # Check the final disappearance from the movie against the authors' apoptosis column.
    end_cause=[]
    for rr in range(len(L)):
        pos=np.where(L[rr]>0)[0]
        if len(pos) and 97<=pos[-1]<241:
            c=pos[-1];end_cause.append(bool(death[rr,max(0,c-2):min(c+4,243)].any()))
    return out,dict(file_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),tracks=len(L),frames=L.shape[1],lineage_positive_p53_missing=missing_signal,all_track_final_disappearances_after_dosing=len(end_cause),disappearances_match_apoptosis=sum(end_cause),rows_joining_late_after_treatment=len(lab),never_tracked_after_dosing=int(updates),families_missing_a_connection=bad,removed_no_evaluable_pairs=dropped)


if __name__=='__main__':
    a,c=au();h,ch=hct()
    for z in a+h:
        for k,of in z['pairs'].items():
            l,r=map(int,k.split('-'));assert len(of)==z['counts'][l] and sum(of)==z['counts'][r]
    qa=dict(AU565=c,HCT116=ch,studies={'AU565':len(a),'HCT116':len(h)},n_supported_transitions=sum(len(v['pairs']) for v in a+h));Path('families.json').write_text(json.dumps(a+h));Path('source.json').write_text(json.dumps(qa,indent=2));print(qa['studies'],ch)
