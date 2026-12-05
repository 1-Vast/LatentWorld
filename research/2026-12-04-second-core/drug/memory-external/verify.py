"""Independent endpoint identities and error reductions from published sources."""
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
from scipy.io import loadmat


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_a204():
    result=json.loads(Path("a204-results.json").read_text())[0]
    table=list(openpyxl.load_workbook("a204.xlsx",read_only=True,data_only=True)['Figure 1'].values)
    endpoints={}
    for i in range(3,50,3):
        name=next(v for v in table[79][i:i+3] if v)
        pair=name.lower().split('+')
        endpoints[pair[0],pair[-1]]=np.log([table[85][i],table[89][i]])
    checks=[]
    for r in result["rows"]:
        if r['day']!=28:continue
        a,b=r['a'],r['b']
        a14,a28=endpoints[a,a]; b14,b28=endpoints[b,b]
        checks.extend([r['obs']-endpoints[a,b][1],r['pred']['kernel']-(a28-a14+b14),
                       r['pred']['clock']-(b28-b14+a14), r['pred']['constant']-(a28+b28)/2,
                       r['pred']['midpoint']-(a28+b28)/2])
    assert max(abs(x) for x in checks)<1e-12
    return dict(quantities=len(checks),max_error=float(max(abs(x) for x in checks)))


def check_mcf7():
    data=loadmat('original/matlab code/cellnum.mat',simplify_cells=True)
    y=json.loads(Path("mcf7-results.json").read_text())
    keys=[('E210nM_palbo250nM','E2dep'),('E210nM_palbo500nM','E210nM_ICI500nM'),
          ('E210nM_palbo750nM','E210nM_ICI750nM')]
    t0=np.array([0,1,3,6,7,14,21,28])
    checks=[]
    for i,((a,b),panel) in enumerate(zip(keys,y['panels'])):
        values=[data['Cellnum_'+k] for k in (a,b)] if i<2 else [data['Cellnum_Long10week'][k]['w0tow5'] for k in (a,b)]
        observed=[np.isfinite(k).any(0) for k in values]
        grid=t0 if i<2 else data['Cellnum_Long10week']['time']
        for r in panel['rows']:
            n=r['day']//7
            q=[np.interp(7*np.arange(n+1),grid[mask],np.log(vals[:,mask].mean(0))) for vals,mask in zip(values,observed)]
            increments=[np.diff(z) for z in q]
            dc=sum(increments[j%2][j] for j in range(n))
            dl=sum(increments[j%2][n-j-1] for j in range(n))
            rs=sum(increments[j%2][0] for j in range(n))
            checks.extend([r['pred']['clock']-dc,r['pred']['kernel']-dl,r['pred']['restart']-rs,
                           r['truth']-np.log(np.mean(r['observed']))])
            if n%2==1: checks.append(r['pred']['clock']-r['pred']['kernel'])
    err=max(abs(x) for x in checks)
    assert err<1e-12
    return dict(quantities=len(checks),max_error=float(err))


def check_washout():
    r=json.loads(Path('washout-results.json').read_text())
    raw=list(openpyxl.load_workbook('prostate9.xlsx',read_only=True,data_only=True)['Ext Fig. 2i'].values)
    checks=[]
    for line,idx,step,rep in [('VCaP',1,8,6),('LNCaP',48,2,1)]:
        avg=lambda time,arm: np.mean(raw[idx+time][1+step*arm:1+step*arm+rep])
        for j,title in enumerate(['DALTAC-1','p300-CBP-inhibitor plus AR-inhibitor','CBPD-409']):
            key=line+'/'+title
            a=2*j+2
            c=r['panels'][key]
            for h in range(2,43):
                direct=(avg(h,a)/avg(h-1,a))*(avg(h-1,0)/avg(0,0))
                clock=(avg(1,a)/avg(0,a))*(avg(h,0)/avg(1,0))
                obs=avg(h,a-1)/avg(0,a-1)
                checks.extend([np.log(direct)-c['pred']['kernel'][h-2],np.log(clock)-c['pred']['clock'][h-2],
                               np.log(obs)-c['observed'][h-2]])
    err=max(abs(x) for x in checks)
    assert err<1e-12
    return dict(quantities=len(checks),max_error=float(err))


if __name__=='__main__':
    files=['PROTOCOL.md','MCF7-PROTOCOL.md','a204.xlsx','mc-data.zip','original/matlab code/cellnum.mat',
           'original/matlab code/E2depICIpalbo_main.m','a204.py','mcf7.py','a204-results.json','mcf7-results.json']
    for name in ['breast-complete.xlsx','prostate9.xlsx','washout.py','washout-results.json','WASHOUT-PROTOCOL.md']:
        if Path(name).is_file():files.append(name)
    out={'a204':check_a204(),'mcf7':check_mcf7(),'washout':check_washout(),'sha256':{k:sha(k) for k in files}}
    Path("verification.json").write_text(json.dumps(out,indent=2))
