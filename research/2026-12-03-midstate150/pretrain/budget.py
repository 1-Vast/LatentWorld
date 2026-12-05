"""Use the remaining two-hour budget and select solely on paired-source development RNA."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time

from native import dump, load_data, natural


def run(*cmd):
    subprocess.run([sys.executable,*map(str,cmd)],check=True)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    first,extended,final=[root/k for k in ("run","continued","selected")]
    while not (root/"pretrain.rc").is_file():
        time.sleep(15)
    if (root/"pretrain.rc").read_text().strip()!="0":
        raise RuntimeError("initial pretraining failed")
    early=json.loads((first/"pretrain.json").read_text())
    spent=early["trace"][-1]["wall_seconds"]
    remaining=max(0,int(7170-spent))
    if remaining>100:
        run(root/"native.py","--mode","pretrain","--out",extended,"--resume-representation",first,
            "--seconds",remaining,"--minimum",10**9,"--max-steps",10**8,"--eval-every",1000,
            "--order-seed",9723,"--learning-rate",.00018)
    available=[first,extended] if remaining>100 else [first]
    final.mkdir(exist_ok=True)
    shutil.copyfile(first/"initial.pt",final/"initial.pt")
    chosen={}
    for name in ("rna","paired"):
        options={}
        for folder in available:
            trace=json.loads((folder/"pretrain.json").read_text())["trace"]
            best=float("inf")
            for item in trace:
                vals=item[name].values()
                score=sum(v["mask_mse"] for v in vals)/len(vals)
                if score<best-.0002:
                    best=score
            options[folder.name]=best
        key=min(options,key=options.get)
        shutil.copyfile(root/key/(name+".pt"),final/(name+".pt"))
        chosen[name]=dict(selected=key,scores=options)
    dump(final/"selection.json",dict(initial_wall_seconds=spent,continuation_budget=remaining,
                                     criterion="mean of MA7 and 31800 masked RNA MSE",arms=chosen))
    run(root/"native.py","--mode","natural","--out",final)
