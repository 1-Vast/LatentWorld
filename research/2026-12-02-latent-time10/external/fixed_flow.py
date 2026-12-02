"""Post-lock check for a one-call readout equivalent to the selected rollout."""
import argparse
import json
from pathlib import Path
import numpy as np
from verify import Replay,read


def main(args):
    choices=json.loads((args.run/"frozen.json").read_text())
    summary={}
    with np.load(args.panel) as z,np.load(args.run/"predictions.npz") as a:
        for name,rule in choices.items():
            t,x=read(z,name,"C1")
            _,q=read(z,name,"C2")
            cfg=rule["grids"][rule["selected"]["world"]]
            assert cfg[1]==0.
            for mode in ("future","full_reference"):
                m=rule["nfit"] if mode=="future" else len(t)
                model=Replay(t[:m],x[:m],cfg)
                tag=name+"_"+mode
                shifted=[]; clipped=[]; boundary=[]; offsets=[]; ratio=[]; beyond=[]; actual=[]
                for i,j,*_ in a[tag+"_meta"]:
                    i,j=int(i),int(j)
                    h=t[j]-t[i]
                    phase,p=model.origins(q[i],"world",cfg[1])
                    src=model.curve(phase,cfg[1]); dst=model.curve(phase+h,cfg[1])
                    full=2**(-h/cfg[2])*(q[i]-src)+dst
                    shifted.append(p@full)
                    keep=phase<=t[m-1]
                    clipped.append((p[keep]/p[keep].sum())@full[keep])
                    boundary.append(float(p[~keep].sum()))
                    offsets.append(float(np.sqrt(np.mean((p@(dst-src))**2))))
                    actual.append(t[j])
                    beyond.append(t[i]>t[m-1])
                    ratio.append(float(np.sqrt(np.mean((p@full-q[i])**2))))
                y=a[tag+"_truth"]; pred=a[tag+"_world"]
                delta=float(np.max(np.abs(np.stack(shifted)-pred)))
                assert delta<1e-10
                mask=np.array(beyond)
                summary[tag]=dict(n=len(y),max_abs_direct_identity_error=delta,
                    average_posterior_mass_at_strictly_post_training_origins=float(np.mean(boundary)),
                    post_training_start_n=int(mask.sum()),
                    post_training_start_average_boundary_mass=float(np.mean(np.array(boundary)[mask])) if mask.any() else None,
                    mean_reference_displacement_rms=float(np.mean(offsets)),
                    mean_predicted_displacement_rms=float(np.mean(ratio)),
                    rmse=float(np.sqrt(np.square(pred-y).mean(1)).mean()),
                    same_clock_remove_duplicate_flat_origins_rmse=float(np.sqrt(np.square(np.stack(clipped)-y).mean(1)).mean()))
    (args.run/"flow-identity.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel",required=True,type=Path)
    ap.add_argument("--run",required=True,type=Path)
    main(ap.parse_args())
