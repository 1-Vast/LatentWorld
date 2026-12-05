"""Recompute the sample-pair and decision counts using the full coordinate tables."""
import hashlib
import itertools
import json
from pathlib import Path

from audit import CH, ROOT, np, pd

aggregate=json.loads(Path("repeatability.json").read_text())
coordinates=pd.read_csv("all_190_x_6.csv")
assert len(coordinates)==190*6
table=coordinates.filter(regex=r"^(x|y)_(screen|follow_[12])$")
x=table[["x_screen","x_follow_1","x_follow_2"]].to_numpy()
y=table[["y_screen","y_follow_1","y_follow_2"]].to_numpy()
first=(x[:,0]*y[:,0])<0
both=first&(x[:,0]*x[:,1]>0)&(x[:,0]*x[:,2]>0)&(y[:,0]*y[:,1]>0)&(y[:,0]*y[:,2]>0)
mean=first&(x[:,0]*(x[:,1]+x[:,2])>0)&(y[:,0]*(y[:,1]+y[:,2])>0)
assert (first==coordinates.opposite_first.to_numpy()).all()
assert (both==coordinates.opposite_in_same_directions_all_screens.to_numpy()).all()
def counts(part):
    return int(np.sum(part))
z=aggregate["busch"]["between_screen_follow_both"]["Vemurafenib"]
assert counts(first)==z["all_pairs_discovery"] and counts(both)==z["all_pairs_confirm"]
assert counts(mean)==aggregate["busch"]["between_screen_follow_mean"]["Vemurafenib"]["all_pairs_confirm"]
coordsunique=coordinates.loc[both,["action_A","action_B"]].drop_duplicates().shape[0]
assert coordsunique==json.loads(Path("busch_190_replicated.json").read_text())["technical_confirmed_unique_pairs"]
fullpair={}
for species,data,file in [("CHLA9_low",aggregate["chla"]["low"],"chla_low_technical_confirmed_pairs.csv"),
    ("CHLA9_high",aggregate["chla"]["high"],"chla_high_technical_confirmed_pairs.csv"),
    ("A673",aggregate["a673"]["triplets"],"a673_technical_confirmed_pairs.csv")]:
    a=pd.read_csv(file)
    assert not a.duplicated().any()
    assert len(a)==sum(s["all_pairs_confirm"] for s in data.values())
    pairs=[]
    for stage, rows in data.items():
        win=rows["winners"]
        for i,j in itertools.combinations(win,2):
            if len(set(win[i]+win[j]))==2 and len(set(win[i]))==len(set(win[j]))==1:pairs.append((stage,i,j))
    assert len(pairs)==sum(s["top_confirm"] for s in data.values())
    fullpair[species]={"observed_menu_pairs_replicated":len(pairs),"replicated_pairwise_contrasts":len(a),"assay_stages":len(data)}
from openpyxl import load_workbook
rd=ROOT/"lcw_stage2_direction100_20261204/raw"
dalin=load_workbook(next(rd.glob("*MOESM6*")),read_only=True)
pmap={s.title:{"rows":s.max_row,"columns":s.max_column,"unique_row_labels":len(set(row[0] for row in s.values))} for s in dalin}
rawch=load_workbook(str(CH/"ec1_cs_raw_all.xlsx"),read_only=True)
names={s.title:[s.max_row,s.max_column] for s in rawch}
rmd=(CH/"2. collateral_screen_analysis.Rmd").read_text()
assert all(x in rmd for x in ["#cols 1-8 are tech rep 1","#cols 9-16 are tech rep 2","#cols 17-24 are tech rep 3"])
d=pd.read_csv(rd/"os/post_treatment.csv")
pvals=sorted(d.variable.dropna().unique())
ctrl=pd.read_csv("all_190_x_4.csv")
v=ctrl[(ctrl.action_A=="Deguelin")&ctrl.action_B.str.startswith("YM155")]
assert len(v)==4
files=["PROTOCOL.md","audit.py","paired_menus.py","inline_pair.py","repeatability.json","busch_190_replicated.json","busch_inline.json","all_190_x_4.csv","all_190_x_6.csv","a673_technical_confirmed_pairs.csv","chla_low_technical_confirmed_pairs.csv","chla_high_technical_confirmed_pairs.csv","a673-methods.pdf"]
report=dict(busch_all_clonepair_drugpair_coordinates=len(coordinates),initial_reversals=counts(first),both_follow=counts(both),mean_follow=counts(mean),action_pairs_with_any_confirmed_reversal=coordsunique,
    all_drug_menu_and_pairwise=fullpair,dalin_workbook=pmap,chla_example_plate_workbook=names,mG63_post_treatment_table_variable_legends=pvals,
    fixed_difference_degu_minus_ym155=v.to_dict("records"),file_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files})
Path("verification.json").write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k not in ("file_sha256","fixed_difference_degu_minus_ym155")})

