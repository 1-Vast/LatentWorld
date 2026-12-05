"""Check study identifiers, sampling labels and coverage without summarizing treatment outcomes."""
from pathlib import Path
import pyreadr
for file in sorted(Path('raw').glob('*.rds')):
    try:
        t=pyreadr.read_r(str(file))[None]
        print(file.name,t.shape,'columns',list(t)[:25],'index',t.index[:4].tolist())
        print({c:list(t[c].dropna().unique()[:32]) for c in t if str(c).lower() in ('drug','treatment','rep','replicate','time','timepoint','type','group','cell','cellline','cycle','conc','concentration','drug_dose','dose','name')})
    except Exception as e:print(type(e).__name__,str(e))

