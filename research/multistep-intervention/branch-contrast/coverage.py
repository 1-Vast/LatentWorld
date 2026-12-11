"""Count measured control groups and reused held wells by their recorded metadata."""
from pathlib import Path
import json,sys
import numpy as np


def main(panel, splits, out):
    partition=json.loads(splits.read_bytes())
    with np.load(panel) as a:
        labels,drugs,ids=a["labels"],a["drug"],a["chemicals"]
    fol={d:i%5 for i,d in enumerate(ids)}
    rows={}
    old=set()
    for i,(label,drug) in enumerate(zip(labels,drugs,strict=True)):
        line,rep,plate,hours,_,dose,_=label
        if fol[drug] not in (0,1):
            old.add((line,rep,plate,hours))
        else:
            rows.setdefault((drug,line,dose,hours),{}).setdefault(rep,[]).append(i)
    indices={k:set() for k in partition}
    for (drug,*_),reps in rows.items():
        if set(reps)=={"rep1","rep2"}:
            part=next(k for k,ls in partition.items() if drug in ls)
            indices[part].update(i for ls in reps.values() for i in ls)
    def loc(i):
        line,rep,plate,h,*_=labels[i]
        return line,rep,plate,h
    controls={k:set(map(loc,ss)) for k,ss in indices.items()}
    plates={}
    for i in indices["test"]:
        line,rep,plate,h,_,dose,_=labels[i]
        plates.setdefault((line,rep,plate,h,dose),{}).setdefault(drugs[i],[]).append(i)
    import itertools
    matched={}
    for (line,rep,_,h,dose),d in plates.items():
        for a,b in itertools.combinations(sorted(d),2):
            matched.setdefault((a,b,line,h,dose),{}).setdefault(rep,set()).update(d[a]+d[b])
    used=set(i for reps in matched.values() if set(reps)=={"rep1","rep2"} for s in reps.values() for i in s)
    record=dict(vehicles={k:len(s) for k,s in controls.items()},
                shared_all_partitions_and_old_fit=len(set.intersection(old,*controls.values())),
                historical_fit_vehicle_groups=len(old),held_unique_active_wells=len(indices["test"]),
                double_challenge_unique_wells=len(used),shared_active_wells=len(used & indices["test"]))
    Path(out).write_text(json.dumps(record,indent=2)+"\n")
    print(record)


if __name__=="__main__":
    main(*[Path(n) for n in sys.argv[1:]])

