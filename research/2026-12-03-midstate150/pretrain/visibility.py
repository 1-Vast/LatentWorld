"""Verify that full refits can change held targets without changing a deployable forecast."""
import argparse
import json
from pathlib import Path
import tempfile
import sys

import numpy as np
import torch

from drug import fit
from forks import experiment


class RestrictRows:
    def __init__(self, matrix, disallowed):
        self.matrix=matrix
        self.disallowed=disallowed
        self.reads=0

    def __getitem__(self, ids):
        if np.any(self.disallowed[ids]):
            raise RuntimeError("held treated RNA accessed by fit")
        self.reads+=1
        return self.matrix[ids]


def main(run, scored, bench, out):
    sys.path.insert(0,str(bench))
    from paper_panel import PaperPanel
    p=PaperPanel()
    line="MCF7"
    p.expression=RestrictRows(p.expression,(p.cell==line)&(p.action!="control"))
    ck=run/"paired-natural.pt"
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp=Path(tmp)
        v,common,_=fit(p,line,ck,"guard",tmp,140)
        saved=np.load(scored/"drug/paired-natural.npz")
        delta=float(np.max(np.abs(saved["pred"][saved["labels"][:,0]==line]-v)))
        if delta>1e-6:raise ValueError(("drug",delta))
        # Positive control for the guard itself.
        try:
            p.expression[np.flatnonzero((p.cell==line)&(p.action!="control"))[:1]]
        except RuntimeError:
            pass
        else:
            raise AssertionError("missing protected read failure")
        old=Path("/root/autodl-tmp/lcw_multistream_20261203/reuse/data/mouse.npz")
        with np.load(old) as d: arch={k:d[k] for k in d.files}
        mask=(arch["rep"]==2)&(arch["dt"]>0)
        rng=np.random.default_rng(263)
        arch["x"][mask]=rng.uniform(.5,4.,size=arch["x"][mask].shape)
        changed=tmp/"changed.npz";np.savez(changed,**arch)
        report={}
        for mode in ("open","direct"):
            experiment(changed,ck,[0,1],[2],mode,tmp,120)
            name="paired-natural-"+mode+"-train01.npz"
            original=np.load(scored/"forks"/name)
            newer=np.load(tmp/name)
            keys=["mid","open","skip"] if mode=="open" else ["mid","direct"]
            for k in keys:
                report[mode+"/"+k]=float(np.max(abs(original[k]-newer[k])))
                if report[mode+"/"+k]>3e-5:raise ValueError((mode,k,report[mode+"/"+k]))
            if mode=="open":
                restarted=float(np.sqrt(np.mean((original["restart"]-newer["restart"])**2)))
                if restarted<=.01:raise ValueError("restart failed to use changed observation")
    out.write_text(json.dumps(dict(guarded_fold=line, allowed_accesses=p.expression.reads,
        drug_max_difference=delta,replaced_held_snapshots=int(mask.sum()),open_refit=report,
        measured_restart_change_rms=restarted),indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for field in ("run","scored","bench","out"): parser.add_argument("--"+field,type=Path,required=True)
    a=parser.parse_args();main(a.run,a.scored,a.bench,a.out)
