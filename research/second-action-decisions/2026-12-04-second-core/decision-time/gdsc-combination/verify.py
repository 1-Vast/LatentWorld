"""Check target consistency and true independent-expansion opportunities."""
from pathlib import Path
import json,io,zlib,zipfile
import numpy as np
import pandas as pd
from prepare import member
def main():
 x=(zipfile.ZipFile('raw/wells.zip').open(member) if Path('raw/wells.zip').exists() else io.BytesIO(zlib.decompress(Path('raw/010.deflate').read_bytes(),-15)))
 use=['lib1_dose','lib2_dose','lib1_conc','lib2_conc','lib1_drug_id','lib2_drug_id','lib1_y','lib2_y','lib1_drug','lib2_drug','inhibition','BARCODE','CELL_ID','MASTER_CELL_ID','POSITION','cmatrix']
 data=pd.read_csv(x,usecols=use,low_memory=False)
 dup=data.duplicated(['BARCODE','POSITION']).sum()
 info=dict(physical_target_duplicate_count=int(dup))
 assert dup==0
 mono=[]
 for i in (1,2):
  mono.append(data[[f'lib{i}_drug',f'lib{i}_dose','BARCODE',f'lib{i}_y']].dropna().set_axis(['label','dose','plate','value'],axis=1))
 all_m=pd.concat(mono)
 ng=all_m.groupby(['plate','label','dose']).value.nunique()
 info['source_single_values_per_label_plate_dose_quantile']=np.quantile(ng,[0,.5,.9,1]).tolist()
 info['source_single_label_uses']=len(ng)
 s=data[data.lib1_dose.eq('D4')&data.lib2_dose.eq('D4')].copy()
 oriented=[]
 for i,j in ((1,2),(2,1)):
  oriented.append(s[['MASTER_CELL_ID','CELL_ID','BARCODE',f'lib{i}_drug_id',f'lib{j}_drug_id',f'lib{i}_conc',f'lib{j}_conc','inhibition']].set_axis(['cell','exp','plate','A','B','ca','cb','y'],axis=1))
 d=pd.concat(oriented)
 rnacells=set(pd.read_pickle('panel.pkl').cell)
 for split in ['plate','exp']:
  groups=[]; k=d.groupby(['cell','A','B','ca','cb',split],as_index=False).y.mean()
  k['side']=k.groupby(['cell','A','B','ca','cb'])[split].rank(method='first').astype(int)
  # Plate-wise comparison is descriptive. Cultures already grouped by genuine expansions in exp view.
  k=k[k.side.isin([1,2])].pivot(index=['cell','A','B','ca','cb'],columns='side',values='y').dropna().reset_index()
  for key,g in k.groupby(['cell','A','ca']):
   if len(g)<3 or g.B.duplicated().any():continue
   r=dict(cell=int(key[0]),candidates=len(g),both=float((g.loc[g[1].idxmax(),2]==g[2].max()) and (g.loc[g[2].idxmax(),1]==g[1].max())),cross_regret=float((g[2].max()-g.loc[g[1].idxmax(),2]+g[1].max()-g.loc[g[2].idxmax(),1])/2))
   groups.append(r)
  m=pd.DataFrame(groups)
  info[split]=dict(pair_cell_units=len(k)//2,centers=int(k.cell.nunique()),RNA_centers=len(set(k.cell)&rnacells),comparable_menus=len(m),menu_centers=int(m.cell.nunique()) if len(m) else 0,mean_cross_regret=float(m.cross_regret.mean()) if len(m) else None,top_match=float(m.both.mean()) if len(m) else None)
 chk={}
 for l in ['patient0','tissue0']:
  a=np.load('fits/'+l+'.npz');b=np.load('poison/'+l+'.npz')
  vals={k:float(abs(a[k]-b[k]).max()) for k in a.files};assert max(vals.values())==0;chk[l]=vals
 info['poisoned_replay']=chk
 q={}
 for scheme in ['patient','tissue']:
  a=pd.read_pickle('fits/held-'+scheme+'.pkl')
  q[scheme]=float(np.max(abs(a['two_output']-(a['effect']+a['residual'])/2)))
  assert q[scheme]<1e-12
 info['projected_E_S_equals_average_of_two_direct_predictions_max_error']=q
 Path('verification.json').write_text(json.dumps(info,indent=2,allow_nan=False));print(info)
if __name__=='__main__':main()
