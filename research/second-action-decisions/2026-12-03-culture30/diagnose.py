from models import *
z=np.load('predictions.npz');res=json.load(open('scores.json'));f=pickle.load(open('frozen_weights.pkl','rb'));b=z['common_mid'];p=z['mid'];c=f['c'];q={}
for s in ['internal','external']:
 i=np.flatnonzero(S==s);temp={}
 for record in res[s]['contexts']:
  j=i[G[i]==record['group']];dev=p[j,0]-b[j,0]; tru=M[j,0]-b[j,0]
  temp[record['group']]=dict(origin_means=[float(X[j[A[j]==a],0].mean()) for a in (0,1)],origin_growth=[float(X[j[A[j]==a],1].mean()) for a in (0,1)],pred_group_offset=float(dev.mean()),actual_group_offset=float(tru.mean()),mid_mae=float(abs(p[j,0]-M[j,0]).mean()),err_pred=float(np.mean((p[j,0]-M[j,0])**2)),err_common=float(np.mean((b[j,0]-M[j,0])**2)),world_correct_minus_swapped=float(record['models']['world']['mse']-record['models']['wrong']['mse']),oracle_correct_minus_swapped=float(record['models']['measured_trained']['mse']-record['models']['wrong_measured']['mse']),action_z_sd=float(np.std((z['world'][j,1]-z['world'][j,0])-(z['skip'][j,1]-z['skip'][j,0]))))
 q[s]=temp
Path('diagnostic.json').write_text(json.dumps(q,indent=2))
for k,v in q['external'].items():print(k,{i:round(v[i],4) for i in ('pred_group_offset','actual_group_offset','mid_mae','world_correct_minus_swapped','oracle_correct_minus_swapped','action_z_sd')})
