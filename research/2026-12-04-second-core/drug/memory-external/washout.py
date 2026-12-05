"""Same-dose, same-line 4-hour pulses scored from sustained treatment only."""
from pathlib import Path
import json

import numpy as np
import openpyxl


def main():
    data=list(openpyxl.load_workbook('prostate9.xlsx',read_only=True,data_only=True)['Ext Fig. 2i'].values)
    raw=np.array([[r[col:col+6] for col in range(1,50,8)] for r in data[1:44]],dtype=float)
    series={'VCaP':raw.mean(axis=-1),'LNCaP':np.array([r[1:15:2] for r in data[48:91]],float)}
    assert data[1][55]=='VCaP' and data[48][15]=='LNCaP' and raw.shape==(43,7,6)
    times=np.arange(0,169,4)
    assert np.array_equal([r[0] for r in data[1:44]],times) and np.array_equal([r[0] for r in data[48:91]],times)
    all_panels={}
    for name,mat in series.items():
        assert np.isfinite(mat).all() and np.min(mat)>0
        log=np.log(mat/mat[0])
        gv=log[:,0]
        for j,title in enumerate(['DALTAC-1','p300-CBP-inhibitor plus AR-inhibitor','CBPD-409']):
            go,ga=log[:,1+2*j],log[:,2+2*j]
            t=times[2:]; k=ga[2:]-ga[1:-1]+gv[1:-1]
            c=ga[1]+gv[2:]-gv[1]
            p=dict(kernel=k,clock=c,restart=ga[1]+gv[1:-1],vehicle_adjusted_restart=c,
                   constant=(4*ga[2:]+(t-4)*gv[2:])/t,midpoint=(c+k)/2,
                   continuous=ga[2:],vehicle=gv[2:])
            for m in ['kernel','clock','restart']:
                p['measured_'+m]=p[m]+go[1]-ga[1]
            y=go[2:]
            all_panels[name+'/'+title]=dict(observed=y.tolist(),pred={a:v.tolist() for a,v in p.items()},
                fold_growth=float(np.exp(y[-1])),observed_minus_continuous=float(y[-1]-ga[-1]),
                scores={a:dict(last_absolute=float(abs(v[-1]-y[-1])),
                      all_rmse=float(np.sqrt(np.mean((v-y)**2)))) for a,v in p.items()})
    panels=list(all_panels.values())
    summary={a:dict(terminal_rmse=float(np.sqrt(np.mean([q['scores'][a]['last_absolute']**2 for q in panels]))),
                    all_rmse=float(np.sqrt(np.mean([q['scores'][a]['all_rmse']**2 for q in panels]))))
             for a in panels[0]['scores']}
    print(summary)
    Path('washout-results.json').write_text(json.dumps(dict(time=times[2:].tolist(),summary=summary,panels=all_panels),
                                                       indent=2,allow_nan=False))


if __name__=='__main__':
    main()
