"""Read experimental vector markers, not fitted curves, and assess three held derivatives."""
from pathlib import Path
import json
import fitz
import numpy as np
import pandas as pd
from types import SimpleNamespace
from experiment import OUT,fit,dump
from model import metrics

COLORS=((1.,0.,1.),(1.,0.,0.),(0.,0.,1.))
DRUGS=("Crizotinib","Alectinib","Ceritinib","Lorlatinib")
FIRST=("Alectinib","Crizotinib","Lorlatinib")


def extract():
    pdf=fitz.open("raw/alk_article.pdf")
    page=pdf[2];objects=page.get_drawings()
    p=np.zeros((3,4));readings=[]
    for j,drug in enumerate(DRUGS):
        xx=(66.8,158.5)[j%2];yy=(121.7,203.1)[j//2]
        lines=[a["rect"] for a in objects if a["color"]==(0.,0.,0.) and len(a["items"])==1]
        xt=sorted({round(r.x0,2) for r in lines if abs(r.y0-yy)<.45 and r.width<.02 and .70<r.height<1.1 and xx-.4<r.x0<xx+62})
        yt=sorted({round(r.y0,2) for r in lines if abs(r.x1-xx)<.45 and .70<r.width<1.1 and r.height<.02 and yy-61<r.y0<yy+.4})
        assert len(xt)==4 and len(yt)==7,(drug,xt,yt)
        xfit=np.polyfit(xt,[-2.,0.,2.,4.],1);yfit=np.polyfit(yt,[150,125,100,75,50,25,0],1)
        assert max(abs(np.polyval(yfit,yt)-np.arange(150,-1,-25)))<.12
        for i,color in enumerate(COLORS):
            markers=[]
            for a in objects:
                r=a["rect"];x=(r.x0+r.x1)/2;y=(r.y0+r.y1)/2
                if a["type"]!="f" or a["fill"]!=color or not (.7<r.width<1.8 and .7<r.height<1.8):continue
                if not(xx<x<xx+67 and yy-61<y<yy+1):continue
                dose=10**np.polyval(xfit,x)
                if abs(np.log10(dose/160))<.06:markers.append((dose,x,y))
            assert len(markers)==1,(drug,i,markers)
            dose,x,y=markers[0]
            bars=[a["rect"] for a in objects if a["color"]==color and len(a["items"])==1 and
                  .01>a["rect"].width and abs(a["rect"].x0-x)<.04 and 0<a["rect"].height and a["rect"].y0<y+.06 and a["rect"].y1>y-.06]
            assert bars,(drug,i,"no supporting error bar")
            error=min(min(abs(r.y0-y),abs(r.y1-y),abs((r.y0+r.y1)/2-y)) for r in bars)
            assert error<.06,(drug,i,error)
            p[i,j]=100-np.polyval(yfit,y)
            readings.append(dict(first=FIRST[i],second=drug,dose_nM=dose,viability=100-p[i,j],center_check_pt=error))
    return p,readings


def main():
    y,readings=extract()
    cols=["GerAlec0","GerCriz0","GerLor0","GH3122p"]
    t=pd.read_csv("raw/alk_counts.gz",sep="\t",usecols=["Gene_ID",*cols])
    assert t.groupby("Gene_ID")[cols].nunique().max().max()==1
    x=t.drop_duplicates("Gene_ID")[cols].to_numpy().T
    delta=x[:3]-x[3]
    d=SimpleNamespace(ids=FIRST,protocol=np.array(FIRST),s=np.tile(x[3],(3,1)),delta=delta,reps=[v[None] for v in delta])
    paths=json.loads((OUT/"lock.json").read_text())["lanes"]
    rows=[];archive={}
    for i in range(3):
        tr=np.setdiff1d(np.arange(3),[i]);b=y[tr].mean(0)
        same=np.array([[aa==bb for bb in DRUGS] for aa in FIRST],float)
        source=same[tr]-same[tr].mean(0)
        c=float(np.sum(source*(y[tr]-b))/np.sum(source**2))
        for lane,path in paths.items():
            h=fit(d,tr,y,b,lane,path)
            pred=dict(measured=h.predict(delta[[i]])[0],predicted=h.predict(delta[tr].mean(0,keepdims=True))[0],common=b,direct=b+c*(same[i]-same[tr].mean(0)))
            for name,v in pred.items():
                rows.append(dict(held=FIRST[i],lane=lane,name=name,**metrics(y[i],v)))
                archive[f"{FIRST[i]}_{lane}_{name}"]=v
            archive[FIRST[i]+"_truth"]=y[i]
    np.savez_compressed(OUT/"alk_predictions.npz",**archive)
    result={lane:{k:{m:float(np.mean([r[m] for r in rows if r["name"]==k and r["lane"]==lane])) for m in ("regret","hit","pair_regret","branch")} for k in ("measured","predicted","common","direct")} for lane in paths}
    dump("alk.json",dict(readings=readings,metrics=result,rows=rows,genes=x.shape[1]))
    print(result["mixed"])


if __name__=="__main__":main()
