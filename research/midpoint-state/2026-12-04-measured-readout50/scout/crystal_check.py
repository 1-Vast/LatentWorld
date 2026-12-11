"""Enumerate whole-menu optima across resistant derivatives without fitting a model."""
from itertools import combinations
from pathlib import Path
import json
import math
import re
from xlsx_read import scan


def run():
    path = next(Path("raw/PMC4388482.1").glob("NIHMS*.xlsx"))
    rows = list(scan(path, "Database 3 - GI50 data"))
    def numeric(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    upper = {}
    for i,row in enumerate(rows[3:],4):
        vals = [numeric(v) for k,v in row.items() if k!="A"+str(i)]
        upper[row["A"+str(i)]] = max((v for v in vals if math.isfinite(v)),default=0)
    # Individual plate dose maxima are not annotated. This stress test also drops
    # legit rounded fits and low values, using the longest plausible dilution range.
    def interior(a,v):
        return upper[a]/10000 < v < upper[a] and not math.isclose(v,float(format(v,".2g")),rel_tol=1e-12)
    groups = {}
    # Use the two first-stage drug series with three named derivatives of multiple parents.
    for first, parents, suffix in [
        ("gefitinib", ["PC9","PC14"], "GR"),
        ("lapatinib", ["MDA-MB-453","SKBR3","AU565"], "LR"),
    ]:
        arms = {}
        for address, line in rows[0].items():
            m = re.fullmatch(r"(.+?) "+suffix+r"([123])", line)
            if not m or m.group(1) not in parents:
                continue
            col=re.sub(r"[0-9]+$","",address)
            assert rows[2][col+"3"]=="Single Agent"
            arms[line] = {row["A"+str(i)]:float(row[col+str(i)]) for i,row in enumerate(rows[3:],4)
                          if col+str(i) in row and "A"+str(i) in row and row[col+str(i)] not in {"ND","NA","N/A"} and re.fullmatch(r"[0-9.eE+\-]+",row[col+str(i)])}
        menu=sorted(set.intersection(*(set(a) for a in arms.values())))
        by_parent={}
        for p in parents:
            members=[(k,v) for k,v in arms.items() if k.startswith(p+" ")]
            opt=[]
            for k, v in members:
                low=min(v[a] for a in menu)
                opt.append({"derivative":k,"min_GI50_uM":low, "minimizers":[a for a in menu if v[a]==low]})
            by_parent[p]=opt
        # Discover a binary reversal using first derivative of each parent. Require both 2 and 3 to confirm.
        confirmations=[]
        for p,q in combinations(parents,2):
            def sign(parent,i,a,b):
                values=arms[f"{parent} {suffix}{i}"]
                return (values[a]<values[b])-(values[a]>values[b])
            discovery=confirmed=interior_discovery=interior_confirmed=0
            pairs=[]
            for a,b in combinations(menu,2):
                s,t=sign(p,1,a,b),sign(q,1,a,b)
                if s*t!=-1: continue
                discovery+=1
                selected=[arms[f"{parent} {suffix}{i}"] for parent in (p,q) for i in (1,2,3)]
                clean=all(interior(action,c[action]) for c in selected for action in (a,b))
                interior_discovery+=int(clean)
                if all(sign(p,i,a,b)==s and sign(q,i,a,b)==t for i in (2,3)):
                    confirmed+=1
                    interior_confirmed+=int(clean)
                    pairs.append(dict(actions=[a,b],interior=clean,GI50s=[[c[a],c[b]] for c in selected]))
            confirmations.append({"parents":[p,q],"discover":discovery,"confirm_in_both_other_derivatives":confirmed,
                                  "interior_discover":interior_discovery,"interior_confirm":interior_confirmed,"confirmed_pairs":pairs})
        groups[first]=dict(n_actions=len(menu),derivative_minima=by_parent,pairwise=confirmations)
    result=Path("crystal-qualification.json")
    result.write_text(json.dumps(groups,indent=2)+"\n")
    print(result.read_text())


if __name__=="__main__":
    run()
