"""Illustrate the previously identified T47D example using the original physical wells."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent/"calibration"))
from probe import panel


def run():
    data=panel("T47D_PacliR")
    a,b=20,23
    p=data["p"][:,1]
    growth=np.exp(data["g"][[a,b],1,:])
    obs=data["total"][a]-data["total"][b]
    curve=lambda x:np.log((growth[0]@np.array([1-x,x]))/(growth[1]@np.array([1-x,x])))
    ds,dr=growth[0]-growth[1]
    threshold=ds/(ds-dr)
    xf=np.linspace(.05,.84,201)
    fig,ax=plt.subplots(figsize=(7.0,4.4),layout="constrained")
    ax.axhline(0,color="#303640",lw=1)
    ax.axhline(obs[1],ls="--",color="#858e9c",lw=1.6,label="Carry over the reference order effect")
    ax.plot(xf,curve(xf),color="#14766a",lw=2.5,label="Reweight measured subgroup growth")
    ax.scatter(p[[0,2]],obs[[0,2]],color="#8d353b",s=54,zorder=4,label="Measured in held-out cultures")
    ax.scatter(p[1],obs[1],marker="s",color="#303640",s=46,zorder=4,label="Measured in the reference culture")
    ax.scatter([threshold],[0],marker="x",color="#14766a",s=50,zorder=3)
    for x,y,name in zip(p,obs,["25% seeded","50% seeded","75% seeded"]):
        ax.annotate(name,(x,y),xytext=(-5,10),textcoords="offset points",fontsize=9)
    ax.set_title("A change in starting composition reverses treatment preference",loc="left",fontsize=13)
    ax.set_xlabel("Starting resistant fraction estimated from day-0 counts")
    ax.set_ylabel("Difference in log growth between orders")
    ax.set_ylim(-1.1,.67)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=8,frameon=False,loc="lower right")
    fig.savefig("order-example.png",dpi=160)
    plt.close(fig)
    Path("order-example.json").write_text(json.dumps(dict(day0_fraction=p.tolist(),measured_difference=obs.tolist(),
            reweighted_prediction=curve(p).tolist(),zero_crossing=float(threshold)),indent=2))


if __name__=="__main__":
    run()
