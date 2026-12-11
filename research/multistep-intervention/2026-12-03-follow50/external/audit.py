"""Independent endpoint recalculation and checks on sources, held groups and aggregate scores."""
import csv,hashlib,json,re
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from sheets import rows

def score(x,y):
    return float((sum((a-b)**2 for a,b in zip(x,y))/len(x))**.5)
def direction(x,y):
    return [(1. if a*b>0 else .5 if abs(b)<1e-12 else 0.) for a,b in zip(x,y) if abs(a)>1e-12]
def check():
    digs=json.load(open('raw/transfer.json'))
    print('source manifest',list(digs)[:2])
    actual={}; flagged=0
    for q in rows('raw/tnbc-27418406.xlsx',0):
        if not q or not isinstance(q[0],str):continue
        times=[int(u) for u in re.findall(r'(\d+)\s*d\s*[TR]',q[0])]
        if len(times)<3:continue
        if len(times)==3:times.append(0)
        ctrl=mean(q[1:4])
        for j,ab in enumerate(['AA','BB','AB','BA']):
            vals=q[4+3*j:7+3*j]; flagged+=len([v for v in vals if not isinstance(v,(float,int))])
            actual[(*times,*ab)]=mean(v for v in vals if isinstance(v,(float,int)))/ctrl-1
    cs=list(csv.DictReader(open('functional_predictions.csv')))
    pred={(*map(int,[x['first_d'],x['first_recovery'],x['second_d'],x['second_recovery']]),x['a'],x['b']):x for x in cs}
    keys=list(actual); assert set(pred)==set(actual) and len(keys)==len(cs)==432
    err=max(abs(actual[k]-float(pred[k]['y'])) for k in keys)
    j=json.load(open('functional_scores.json'))['scores']; gap=0.; folds=defaultdict(dict)
    counts={}
    def signed(keys,y,p):
        return {'n':len(y),'nonzero':len(direction(y,p)),'rmse':score(y,p),'sign_accuracy':float(np.mean(direction(y,p)))}
    for m in j:
        def calc(pairs):
            a=[actual[k]-actual[l] for k,l in pairs]
            p=[float(pred[k][m])-float(pred[l][m]) for k,l in pairs]
            return signed(keys,a,p)
        times=sorted(set(k[:4] for k in keys))
        sets={'equal_time_reverse':[(t+tuple('AB'),t+tuple('BA')) for t in times if t[0]==t[2]],
              'unequal_time_reverse':[(t+tuple('AB'),t+tuple('BA')) for t in times if t[0]!=t[2]],
              'second_choice':[(t+(a,'A'),t+(a,'B')) for t in times for a in 'AB'],
              'fixed_last_history':[(t+('A',b),t+('B',b)) for t in times for b in 'AB']}
        for name,pairs in sets.items():
            s=calc(pairs); counts[name]=[s['n'],s['nonzero']]
            for a in ('rmse','sign_accuracy'):gap=max(gap,abs(s[a]-j[m][name][a]))
            if name in ('equal_time_reverse','second_choice'):
                for t0 in sorted({k[:2] for k,l in pairs}):
                    folds[str(t0)].setdefault(m,{})[name]=calc([(k,l) for k,l in pairs if k[:2]==t0])
    source={}
    for i,cn in enumerate(['A375','PANC1'],1):
        dat=list(csv.DictReader(open('raw/table%d.csv'%i)))
        names=sorted(set(r['first_compound'] for r in dat))
        mp={k:i for i,k in enumerate(names)}
        source[cn]={(mp[r['first_compound']],mp[r['second_compound']]):float(r['synergy_measure']) for r in dat}
    alternatives={c:{} for c in ['AsPC1','BXPC3','Capan1','DAN_G']}
    for v in csv.DictReader(open('raw/table3.csv')):
        a,b=v['pretreatment_treatment'].split('_',1)
        if a in mp and b in mp:
            for c in alternatives:alternatives[c][mp[a],mp[b]]=float(v[c])
    source.update(alternatives)
    cx=json.load(open('cross_scores.json'))['scores']
    u=defaultdict(list);aerr=0.; scanned=0
    for row in csv.DictReader(open('cross_predictions.csv')):
        s=row['source'];t=row['target'];task=row['task'];i,jj=int(row['i']),int(row['j']);raw=source[t][i,jj]
        if task=='order':raw-=source[t][jj,i]
        p=float(row['prediction']);aerr=max(aerr,abs(raw-float(row['actual'])));scanned+=1
        if row['model']=='observed_source':
            v=source[s][i,jj]
            if task=='order':v-=source[s][jj,i]
            aerr=max(aerr,abs(v-p))
        u[s,t,row['model'],task].append((raw,p))
    cgap=0.
    for (s,t,m,task),v in u.items():
        x,y=zip(*v);summary=cx[s+'→'+t][m][task]
        cgap=max(cgap,abs(summary['rmse']-score(x,y)),abs(summary['signed_accuracy']-mean(direction(x,y))))
    assert max(err,aerr,gap,cgap)<1e-12
    # Fixed mean of whole order by first/second IDs as further diagnostic of majority performance.
    baselines={}
    for task,pairs in sets.items():
        y=[];p=[]
        for k,l in pairs:
            train=[(ko,lo) for ko,lo in pairs if k[:2]!=ko[:2] and (k[4:],l[4:])==(ko[4:],lo[4:])]
            y.append(actual[k]-actual[l]);p.append(mean(actual[x]-actual[z] for x,z in train))
        baselines[task]=signed(pairs,y,p)
    data={'functional_source_rows':len(actual),'functional_final_flagged_values':flagged,'functional_label_max':err,'functional_scores_max':gap,'denominators':[counts], 'folds':folds,'extra_mean_order_training_only':baselines,'cross_source_keys_scanned':scanned,'cross_source_max':aerr,'cross_score_max':cgap,'matched_source_independent_tables':{k:len(v) for k,v in alternatives.items()}}
    Path('audit.json').write_text(json.dumps(data,indent=2));print('audit',err,gap,scanned,aerr,cgap,baselines)
if __name__=='__main__':check()
