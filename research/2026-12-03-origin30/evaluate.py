import model as md
from model import *
c=json.load(open('development.json'))['best'];cs=tuple(C);base,b,w,weights=predict(c,cs);full=base+b+w;v0,b0,w0,_=predict(cfg,cs);v0=v0+b0+w0
assert np.allclose(v0-(b0+w0),base);rng=np.random.default_rng(41143)
p={'full':full,'zero':base,'between':base+b,'within':base+w,'v0':v0}
# Technical negative control: shuffle the well update conditional on plate, drug and intended clock.
perm=np.tile(np.arange(N),(128,1))
for v in perm:
 for u in grp.values():
  if len(u)>1:
   z=rng.permutation(u);v[z]=np.roll(z,1)
swaps=base[None,:]+b[None,:]+w[perm]
table=[]
for g,j in grp.items():
 if S[j[0]] not in ['fresh_branch','fresh_dose'] or not MATCH[j[0]]:continue
 met={k:stats(Y[j],base[j],v[j]) for k,v in p.items()};q=met['full'];r=Y[j]-base[j];boot=rng.choice(j,(1600,len(j)),replace=True);gain=np.mean((Y[boot]-base[boot])**2-(Y[boot]-full[boot])**2,axis=1);devmean=np.mean(Y[boot]-base[boot],axis=1);lo,hi=np.percentile(devmean,[2.5,97.5])
 midmean=float(r.mean());dir_ok=bool(lo<=0<=hi or q['predicted']*midmean>0)
 isprimary=(P[j[0]] in ['GH1818','GH1825','Yang14d'] and (H[j[0]]==24 or (P[j[0]]=='Yang14d' and H[j[0]]>300)))
 table.append(dict(plate=P[j[0]],line=L[j[0]],h=float(H[j[0]]),n=len(j),n_wells=len(set(col('well')[j])),primary=bool(isprimary),m=met,obs_mean_ci=[lo,hi],raw_mse_gain_ci=np.percentile(gain,[2.5,97.5]).tolist(),swap_rmse=float(np.mean((swaps[:,j]-Y[j])**2)**.5),direction_ok=dir_ok,passed=bool(q['r2']>0 and q['within']>0 and dir_ok)))
passgate=all(x['passed'] for x in table if x['primary']);assert sum(x['primary'] for x in table)==4
Path('gate.json').write_text(json.dumps(dict(primary=table,gate=passgate,weights=weights['gain'].tolist(),permutations=128,decision='open_second_stage' if passgate else 'keep_zero_fallback'),indent=2))
np.savez_compressed('frozen-predictions.npz',**p,b=b,w=w,swaps=swaps,perms=perm);pickle.dump(dict(config=c,fit=weights,development_batches=cs),open('weights.pkl','wb'))
for z in table:
 v=z['m']['full'];print(z['plate'],z['h'],z['n'],z['primary'],*[round(v[n],4) for n in ['r2','within','measured','predicted']],z['direction_ok'],z['passed'])
print('decision',passgate,weights['gain'])
