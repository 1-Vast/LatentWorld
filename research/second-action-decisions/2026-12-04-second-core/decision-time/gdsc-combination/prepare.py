"""Prepare fixed-dose GDSC010 panels with measured and independently identifiable singles."""
from pathlib import Path
import json,hashlib,zlib,zipfile,sys
import numpy as np
import pandas as pd

raw=Path('raw')
rna_path=Path('/root/autodl-tmp/lcw_menu50_20261203.uE2PHH/gdsc-exp.csv')
axis_path=Path('/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz')
member='combo_well_stats_GDSC_010_11May22.csv'
def fingerprint(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 import io
 if Path('raw/wells.zip').exists():
  archive=zipfile.ZipFile('raw/wells.zip')
  source=archive.open(member)
 else:
  source=io.BytesIO(zlib.decompress(Path('raw/010.deflate').read_bytes(),-15))
 ids='BARCODE MASTER_CELL_ID CELL_ID TISSUE lib1_drug_id lib2_drug_id lib1_dose lib2_dose lib1_conc lib2_conc lib1_y lib2_y lib1_drug lib2_drug inhibition cmatrix'.split()
 w=pd.read_csv(source,usecols=ids,low_memory=False)
 original=len(w)
 good_doses=['D3','D4','D5']
 w=w[w.lib1_dose.isin(good_doses)&w.lib2_dose.isin(good_doses)].copy()
 summ=pd.read_csv('raw/summary.csv')
 ident=summ[['MASTER_CELL_ID','SIDM','TISSUE']].drop_duplicates()
 assert not ident.MASTER_CELL_ID.duplicated().any()
 passports=pd.read_csv('raw/passports.csv.gz')
 ident=ident.merge(passports[['model_id','BROAD_ID','patient_id']],left_on='SIDM',right_on='model_id',validate='one_to_one')
 expr=pd.read_csv(rna_path,index_col=0)
 assert expr.index.is_unique
 keys=['BARCODE','MASTER_CELL_ID','CELL_ID','drug','dose','conc']
 mono=[]
 for i in (1,2):
  col=f'lib{i}_'
  z=w.rename(columns={col+'drug_id':'drug',col+'dose':'dose',col+'conc':'conc',col+'y':'single',col+'drug':'single_tag'})
  mono.append(z[keys+['single_tag','single']])
 mono=pd.concat(mono,ignore_index=True).dropna()
 all_counts=len(mono)
 copies=mono.groupby(keys,dropna=False).single.nunique()
 # Multiple readings for the same drug/dose/plate may reflect repeated single-agent layout tags.
 singles=mono.drop_duplicates(keys+['single_tag','single'])
 assert not singles.duplicated(keys+['single_tag']).any()
 mono=singles.groupby(keys,as_index=False).single.mean()
 grouped=mono.groupby(['MASTER_CELL_ID','drug','dose','conc'],as_index=False).single.mean()
 same=w[w.lib1_dose.eq(w.lib2_dose)].dropna().copy()
 meta=['MASTER_CELL_ID','CELL_ID','BARCODE','lib1_drug_id','lib2_drug_id','lib1_dose','lib2_dose','lib1_conc','lib2_conc','cmatrix']
 for i in (1,2):
  col=f'lib{i}_'
  same=same.merge(grouped.rename(columns={'drug':col+'drug_id','dose':col+'dose','conc':col+'conc','single':f'i{i}'}),on=['MASTER_CELL_ID',col+'drug_id',col+'dose',col+'conc'],validate='many_to_one')
 assert not same.duplicated(['BARCODE','cmatrix','lib1_dose','lib2_dose']).any()
 drug_names=pd.concat([summ[[f'lib{i}_ID',f'lib{i}_name']].set_axis(['drug','name'],axis=1) for i in (1,2)]).drop_duplicates()
 assert not drug_names.drug.duplicated().any()
 for i in (1,2): same[f'd{i}']=same[f'lib{i}_drug_id'].map(drug_names.set_index('drug').name)
 assert same[['d1','d2']].notna().all().all()
 # Write both possible roles. Pool independently measured combo wells across replicate barcodes.
 base=[]
 for a,b in ((1,2),(2,1)):
  base.append(same[['MASTER_CELL_ID','CELL_ID','BARCODE','lib1_dose',f'd{a}',f'd{b}',f'lib{a}_conc',f'lib{b}_conc',f'i{a}',f'i{b}','inhibition']].set_axis(
  ['cell','expansion','plate','dose','A','B','concA','concB','a','b','y'],axis=1))
 x=pd.concat(base).merge(ident.rename(columns={'MASTER_CELL_ID':'cell','TISSUE':'tissue','SIDM':'sidm','patient_id':'patient','BROAD_ID':'depmap'}),on='cell',validate='many_to_one')
 # Actual dose, without rounding, defines the anchor menu.
 labels=['cell','sidm','patient','tissue','depmap','dose','A','B','concA','concB']
 x['patient']=x.patient.fillna(x.sidm)
 x['depmap']=x.depmap.fillna('')
 agg=x.groupby(labels,as_index=False).agg(a=('a','mean'),b=('b','mean'),y=('y','mean'),n=('plate','nunique'),growths=('expansion','nunique'))
 raw_reps=x.groupby(labels,as_index=False).agg(sd=('y','std'),n=('plate','nunique'))
 available=agg[agg.depmap.isin(expr.index)].copy()
 available.to_pickle('panel.pkl')
 r=expr.loc[available.depmap.unique()].dropna(axis=1)
 assert len(r)>100
 np.savez_compressed('rna.npz',names=r.index.astype(str).to_numpy(dtype='U'),genes=r.columns.to_numpy(dtype='U'),values=r.values)
 formal=np.load(axis_path,allow_pickle=False)['symbols'].astype(str)
 info=dict(source_member=member,source_rows=original,raw_primary_wells=int((same.lib1_dose=='D4').sum()),wells_matched=int(len(same)),cells_before_RNA=int(agg.cell.nunique()),RNA_cells=int(available.cell.nunique()),patients=int(available.patient.nunique()),tissues=int(available.tissue.nunique()),RNA_features=r.shape[1],formal_overlap=len(set(formal)&set(r.columns)),all_drugs=int(agg.A.nunique()),all_pairs=int(agg.apply(lambda o:tuple(sorted([o.A,o.B])),axis=1).nunique()),RNA_rows_directed=len(available),duplicate_mono_join_rows=all_counts,distinct_mono_plate_doses=len(mono),separate_mono_tags_for_these_plate_doses=len(singles),mono_keys_multiple_raw_value=int((copies>1).sum()),distinct_primary_measured_combos=int((agg.dose=='D4').sum()//2),multi_plate_primary=int(((agg.dose=='D4')&(agg.n>1)).sum()//2),multi_expansion_primary=int(((agg.dose=='D4')&(agg.growths>1)).sum()//2),primary_raw_replicate_difference_median_SD=float(raw_reps.loc[(raw_reps.dose=='D4')&(raw_reps.n>1),'sd'].median()),target_range=[float(same.inhibition.min()),float(same.inhibition.max())],raw_fraction_outside=float(((same.inhibition<0)|(same.inhibition>1)).mean()),single_range=[float(grouped.single.min()),float(grouped.single.max())],rna_sha=fingerprint(rna_path),passport_sha=fingerprint(raw/'passports.csv.gz'),summary_sha=fingerprint(raw/'summary.csv'))
 Path('panel.json').write_text(json.dumps(info,indent=2,allow_nan=False)); print(info,flush=True)
if __name__=='__main__':main()

