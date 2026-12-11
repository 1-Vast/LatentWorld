"""Predict the measured MCF7 alternating trajectories using constant arms only."""
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def curve_functions(grid, sides):
    curves = []
    for a in sides:
        mask = np.any(np.isfinite(a), axis=0)
        assert np.all(a[:,mask] > 0) and np.all(a[:,0] == 1)
        curves.append((grid[mask], np.log(np.mean(a[:,mask],axis=0))))
    def g(k,t):
        times,obs=curves[k]
        assert times[0] <= t <= times[-1]
        return np.interp(t,times,obs)
    return g,min(x[0][-1] for x in curves)


def predict(g, actions, durations):
    t=sum(durations)
    start=0
    clock=kernel=restart=constant=0.
    for a,dt in zip(actions,durations):
        end=start+dt
        clock+=g(a,end)-g(a,start)
        kernel+=g(a,t-start)-g(a,t-end)
        restart+=g(a,dt)
        constant+=g(a,t)*dt/t
        start=end
    return dict(clock=float(clock),kernel=float(kernel),restart=float(restart),
                constant=float(constant),midpoint=float((kernel+clock)/2))


def score_panel(title,grid,sides,held):
    g,limit=curve_functions(grid,sides)
    rows=[]
    for j,day in enumerate(grid):
        if day<=7 or day>limit or not np.all(np.isfinite(held[:,j])):
            continue
        assert day==int(day) and day%7==0
        days=[7]*(int(day)//7)
        actions=np.arange(len(days))%2
        pred=predict(g,actions,days)
        rev=predict(g,list(reversed(actions)),list(reversed(days)))
        assert abs(pred['kernel']-rev['clock'])<1e-10
        prev_pred=predict(g,actions[:-1],days[:-1])
        prev=np.where(grid==day-7)[0].item()
        assert np.all(held[:,prev]>0) and np.all(held[:,j]>0)
        mid=np.log(held[:,prev].mean())
        obs=np.log(held[:,j].mean())
        for k,p in list(pred.items()):
            pred["measured_"+k]=float(mid+p-prev_pred[k])
        rows.append(dict(day=int(day),truth=float(obs),observed=held[:,j].tolist(),
                         first_drug_at_all_times=float(g(0,day)),pred=pred))
    assert rows
    return dict(panel=title,max_common_duration=int(limit),rows=rows,
                metrics={k:dict(all_rmse=float(np.sqrt(np.mean([(r["pred"][k]-r["truth"])**2 for r in rows]))),
                             last_error=float(rows[-1]["pred"][k]-rows[-1]["truth"]))
                         for k in rows[0]['pred']})


def main():
    base=Path("original/matlab code")
    x=loadmat(base/'cellnum.mat',simplify_cells=True)
    assert 'timepro = [0,1,3,6,7,14,21,28];' in (base/'E2depICIpalbo_main.m').read_text()
    timer=np.array([0,1,3,6,7,14,21,28])
    panels=[]
    for title,a,b in [('3A','E210nM_palbo250nM','E2dep'),('3B','E210nM_palbo500nM','E210nM_ICI500nM')]:
        panels.append(score_panel(title,timer,[x['Cellnum_'+a],x['Cellnum_'+b]],x['Cellnum_Alter_'+a+'_'+b]))
    long=x['Cellnum_Long10week']
    a,b='E210nM_palbo750nM','E210nM_ICI750nM'
    panels.append(score_panel('4A',long['time'],[long[a]['w0tow5'],long[b]['w0tow5']],
                              long['Alter_'+a+'_'+b]['w0tow5']))
    methods=list(panels[0]['metrics'])
    summary={}
    for k in methods:
        s=[p['metrics'][k] for p in panels]
        summary[k]=dict(equal_schedule_rmse=float(np.sqrt(np.mean([a['all_rmse']**2 for a in s]))),
                        final_rmse=float(np.sqrt(np.mean([a['last_error']**2 for a in s]))))
    print(summary)
    Path('mcf7-results.json').write_text(json.dumps(dict(panels=panels,summary=summary),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
