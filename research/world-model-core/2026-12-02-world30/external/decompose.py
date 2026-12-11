"""Separate matched-window mean error from individual response error, using frozen estimates."""
import argparse
import json
from pathlib import Path

import numpy as np


def aggregate(rows):
    out = []
    for width in sorted({w for w,_ in rows}):
        out.append(np.mean([v for w,v in rows if w==width],axis=0))
    return np.mean(out,axis=0)


def main(run):
    r = json.loads((run/"scores.json").read_bytes())
    groups={}
    maxerr=0.
    with np.load(run/"predictions.npz",allow_pickle=False) as saved:
        for row in r["records"]:
            key=f'{row["panel"]}_k{row["pair"]}_'
            y=saved[key+"truth"]
            for mode in ("one","three","carry","direct_one","direct_three","mean","restart"):
                residual=saved[key+mode]-y
                squared=float((residual**2).mean())
                mean_part=float((residual.mean(0)**2).mean())
                within=float(residual.var(0).mean())
                maxerr=max(maxerr,abs(squared-mean_part-within))
                groups.setdefault((row["rep"],mode),[]).append((row["width"],[squared,mean_part,within]))
    assert maxerr<1e-12
    result={}
    for (rep,method),rows in groups.items():
        result.setdefault(rep,{})[method]=aggregate(rows)
    methods=result[4].keys()
    merged={k:(result[4][k]+result[5][k])/2 for k in methods}
    table=lambda data:{k:dict(zip(("mse","mean_bias_sq","within_residual_variance"),v.tolist())) for k,v in data.items()}
    report={"repeats":{k:table(t) for k,t in result.items()},"macro":table(merged),"max_identity_error":maxerr}
    (run/"decomposition.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report["macro"],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
