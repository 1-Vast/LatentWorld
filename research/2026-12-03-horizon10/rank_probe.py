"""Post-lock equality and subspace diagnostics for the full-gene direct ridge."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from study import read, panel_features, general_ridge, direct_ridge, metric, dump


def measure(args):
    sys.path.insert(0,str(args.previous.resolve()))
    from model import World
    result={}
    for study_path in sorted(args.runs.iterdir()):
        if not study_path.is_dir(): continue
        study=study_path.name
        panel=args.cuomo if study=="cuomo" else args.source/(study+".npz")
        raw,groups,names,folds=read(SimpleNamespace(study=study,panel=panel,previous=args.previous))
        for features in sorted(study_path.iterdir()):
            scores={}
            swap_scores={}
            replay=[]
            for i,role in enumerate(folds):
                root=features/f"fold{i}"
                locked=json.loads((root/"frozen.json").read_text())
                with np.load(root/"test.npz",allow_pickle=False) as f:
                    q={key:f[key] for key in f.files}
                base=World.load(root/"base.npz")
                train=role=="train"
                x,genes=(raw,names) if study=="cuomo" else panel_features(raw,names,train,features.name)
                assert list(genes)==locked["features"]
                j=locked["ridge"]
                M=general_ridge(base,x[train],groups[train])[j]
                I=np.eye(len(genes)); carry=(.5,1.)[j//5]
                P=base.a["basis"]@base.a["basis"].T; Q=I-P
                d=M-carry*I
                pp,pq,qp,qq=P@d@P,P@d@Q,Q@d@P,Q@d@Q
                fixed=carry*I+pp
                maps={"rank15_update":fixed,"within_subspaces":fixed+qq,
                      "cross_subspaces":fixed+pq+qp,"full":fixed+qq+pq+qp,
                      "scalar_only":carry*I}
                for key,matrix in maps.items():
                    y=direct_ridge(base,q,matrix)
                    if key=="full":
                        diff=np.abs(y-q["ridge"]).max()
                        assert diff<1e-10
                        replay.append(float(diff))
                    scores.setdefault(key,{}).update(metric(y,q)["by_group"])
                # Keep own RNA and same true calendar position. Swap predicted changes only,
                # comparing within one held fold and averaging foreign donor/culture groups equally.
                for model in ("open","direct","same_direct","ridge","persistence"):
                    delta=q[model]-q["origin"]
                    swapped=[]
                    for row in range(len(delta)):
                        keep=(q["actual"]==q["actual"][row]) & (q["groups"]!=q["groups"][row])
                        peer_groups=np.unique(q["groups"][keep])
                        if not len(peer_groups):raise ValueError("Need a separate held group at the same time")
                        sq=(q["origin"][row]+delta[keep]-q["truth"][row])**2
                        err=np.sqrt(sq.mean(axis=1))
                        swapped.append(np.mean([err[q["groups"][keep]==g].mean() for g in peer_groups]))
                    own=np.sqrt(np.mean((q[model]-q["truth"])**2,axis=1))
                    advantage=own-np.array(swapped)
                    dest=swap_scores.setdefault(model,{})
                    for g in np.unique(q["groups"]):dest[g]=float(advantage[q["groups"]==g].mean())
            def summarize(rows):
                return {k:{"macro":float(np.mean(list(v.values()))),"by_group":v}
                        for k,v in rows.items()}
            result[study+"/"+features.name]={"direct_readout":summarize(scores),
                        "own_minus_foreign_predicted_change":summarize(swap_scores),
                        "maximum_full_readout_replay_error":max(replay)}
    dump(args.out,result)
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","source","cuomo","previous","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    measure(ap.parse_args())
