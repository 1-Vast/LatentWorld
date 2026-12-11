from models import *
import torch
from torch import nn
torch.set_num_threads(1);dt=torch.float32
def ten(x):return torch.as_tensor(x,dtype=dt)
i=np.flatnonzero(np.isin(S,['fit','dev']));n=N
mid=np.column_stack([X[:,0]+M[:,0],M[:,1:]]);mu=np.vstack([X[i],mid[i]]).mean(0);sd=np.vstack([X[i],mid[i]]).std(0).clip(.1)
x=ten((X-mu)/sd);m=ten((mid-mu)/sd);truth=ten((X[:,0]+Y-mu[0])/sd[0]);w=ten(weights(i,.5));tree=np.load('predictions.npz')
def ctx(a,k):
 # Stage 2 always knows the history of the common first pulse, delay to decision and the 36h horizon.
 d=np.log1p(T/24);return ten(np.column_stack([Q,d,np.full(N,0 if k==1 else np.log(2.5)),np.ones(N) if k==1 else a,np.full(N,0 if k==1 else 1),(T<25)*0 if k==1 else (T<25)*a]))
h1=ctx(A,1)
class Step(nn.Module):
 def __init__(self):
  super().__init__();self.f=nn.Sequential(nn.Linear(14,24),nn.Tanh(),nn.Linear(24,3))
 def forward(self,state,action):return state+self.f(torch.cat([x,state,action],1))
pred={};weights_out={}
for mode in ['world','direct']:
 out=[];restart=[];swaps=[]
 for seed in [7,19,41]:
  torch.manual_seed(seed);model=Step();opt=torch.optim.Adam(model.parameters(),lr=.009,weight_decay=.003);h2=ctx(A,2)
  for ep in range(240):
   first=model(x,h1);last=model(first if mode=='world' else x,h2)
   loss=(((last[i,0]-truth[i])**2+.35*((first[i]-m[i])**2).mean(1))*w).mean()
   opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   first=model(x,h1);op=lambda cl,ac:(model(cl,ctx(ac,2))[:,0].numpy()*sd[0]+mu[0]-X[:,0])
   out.append(np.column_stack([op(first if mode=='world' else x,np.full(N,k)) for k in [0,1]]));restart.append(np.column_stack([op(m,np.full(N,k)) for k in [0,1]]))
   if mode=='world':
    v=tree['perms'];swaps.append(np.array([op(x+(first-x)[j],A) for j in v]))
  weights_out[(mode,seed)]=model.state_dict()
 pred[mode]=np.mean(out,0)
 if mode=='world':pred['restart']=np.mean(restart,0);pred['wrong']=np.mean(swaps,0)
np.savez_compressed('shared-predictions.npz',**pred);torch.save(dict(weights=weights_out,origin=mu,scale=sd),'shared-weights.pt')
summ={}
for s in ['internal','external']:
 j=np.flatnonzero(S==s);rr={}
 for k,v in pred.items():
  if k=='wrong':rr[k]={'rmse':float(np.sqrt(np.mean([metrics(u,j)[0] for u in v])))};continue
  mse=metrics(v[np.arange(N),A],j)[0];tr=[];pr=[]
  for g in np.unique(G[j]):
   sub=j[G[j]==g];tr.append(Y[sub[A[sub]==1]].mean()-Y[sub[A[sub]==0]].mean());pr.append((v[sub,1]-v[sub,0]).mean())
  rr[k]={'rmse':float(np.sqrt(mse)),'branch_rmse':float(np.mean((np.array(tr)-pr)**2)**.5),'right':int(np.sum((np.array(tr)<0)==(np.array(pr)<0)))}
 summ[s]=rr
Path('shared-scores.json').write_text(json.dumps(summ,indent=2));print(summ)
