"""Verify public source fingerprints, independent matched-control scoring and fold sizes."""
import csv,json,hashlib,pathlib,math
from statistics import mean
report={}
for name,url,size,kind,digest in json.load(open('raw/transfer.json')):
    b=pathlib.Path('raw',name).read_bytes()
    assert len(b)==size and hashlib.new(kind,b).hexdigest()==digest
    report[name]=dict(bytes=size,algorithm=kind,digest=digest)
data=list(csv.DictReader(open('matched_predictions.csv')))
rows={(int(r['t1']),int(r['r1']),int(r['t2']),int(r['r2']),r['a'],r['b']):(float(r['observed']),float(r['predicted'])) for r in data}
tim=sorted({k[:4] for k in rows}); obs=json.load(open('matched.json')); gaps=[]
for name,p in {'primary_equal_duration_reverse':[(t+('A','B'),t+('B','A')) for t in tim if t[0]==t[2]],'second_choice':[(t+(a,'A'),t+(a,'B')) for a in 'AB' for t in tim]}.items():
    ds=[tuple(x-y for x,y in zip(rows[k],rows[l])) for k,l in p]
    gaps.append(abs(math.sqrt(mean((x-y)**2 for x,y in ds))-obs[name]['rmse']))
    gaps.append(abs(mean(1 if x*y>0 else .5 if abs(y)<=1e-12 else 0 for x,y in ds if abs(x)>1e-12)-obs[name]['sign_accuracy']))
assert max(gaps)<1e-14
p=pathlib.Path('source_verification.json')
p.write_text(json.dumps({'official_fingerprints':report,'matched_metrics_check_max_abs_difference':max(gaps),'matched_control_biological_systems':1,'matched_per_fold_endpoint_counts':[sum(k[:2]==h for k in rows) for h in sorted({k[:2] for k in rows})]},indent=2))
print(len(report),max(gaps))
