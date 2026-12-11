"""Export the selected mixtures as a single callable head and check their numerical equivalence."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import torch
from native_readout import Native
from branch_transition import BranchTransition, directions, native_latent
from operators import interaction, ridge_coef
from study import Fold, read
from study_cv import SPECS, save, sha


def compile_head(m,path):
    f=m.f
    mix={-1:1.}
    for n in path:
        amount=SPECS[n][1]
        mix={k:v*(1-amount) for k,v in mix.items()}
        mix[n]=amount
    # Exact affine action readout on the study's design support.
    a=m.a
    design=np.column_stack((np.ones(len(a)),a))
    main_coef=np.linalg.lstsq(design,f.base,rcond=None)[0]
    assert np.max(abs(design@main_coef-f.base))<1e-8
    branch_coef=ridge_coef(m.ad,f.dy,m.w,.6)
    common=mix[-1]*main_coef
    context=np.zeros((m.z.shape[1]*a.shape[1],f.base.shape[1]))
    pred_mat=[[mix[-1]*np.eye(4) for _ in pair] for pair in m.members]
    ref_mat=[[np.zeros((4,4)) for _ in pair] for pair in m.members]
    for n in path:
        (cm,amp,gain,kind,rank,extra,mask,support),_=SPECS[n]
        v=mix[n]
        c=(1-cm)*main_coef.copy()
        c[1:]+=cm*branch_coef
        c[0]+=cm*m.common_anchor
        c*=amp
        c[0]+=(1-amp)*m.common_anchor
        common+=v*c
        basis=directions(f.dy,m.ad,m.w,kind,rank) if kind else None
        for t,pair in enumerate(m.members):
            for s,net in enumerate(pair):
                proj=np.eye(4)
                if basis is not None:
                    axes=basis@net.readout.weight.detach().numpy().astype(float)
                    proj=np.linalg.pinv(axes,rcond=1e-7)@axes
                pred_mat[t][s]+=v*gain*proj
                ref_mat[t][s]+=v*gain*proj
        if not extra:
            continue
        main=(1-cm)*(f.base-m.common_anchor)+cm*m.main
        p=amp*main+m.common_anchor+gain*m.native(m.z,"open",basis)
        target=(f.dy-p[f.i]+p[f.j])@basis.T
        zs=m.z[m.group[f.i]]-m.center
        phi=interaction(zs,m.ad)
        blocks=[phi]
        if mask:
            for k in range(zs.shape[1]):
                x=zs.copy()
                x[:,k]=0
                blocks.append(interaction(x,m.ad))
        w=ridge_coef(np.vstack(blocks),np.tile(target,(len(blocks),1)),
                     np.tile(m.w,len(blocks)),2.)
        if support:
            _,sing,vt=np.linalg.svd(phi*np.sqrt(m.w[:,None]),full_matrices=False)
            b=vt[sing>max(1e-12,sing[0]*1e-7)]
            w=b.T@(b@w)
        context+=v*extra*w@basis
    return dict(main=common,context=context,center=m.center,pred=np.array(pred_mat),ref=np.array(ref_mat),
                members=[[net.state_dict() for net in pair] for pair in m.members])


class ExportedStep:
    def __init__(self,data):
        self.d=data
        self.nets=[]
        for states in data["members"]:
            pair=[]
            for state in states:
                net=Native()
                net.load_state_dict(state)
                pair.append(net.eval())
            self.nets.append(pair)

    @torch.no_grad()
    def __call__(self,z,a):
        d=self.d
        x=np.column_stack((np.ones(len(a)),a))@d["main"]
        x+=interaction(z-d["center"],a)@d["context"]
        ref=np.broadcast_to(d["center"],z.shape).copy()
        for t,pair in enumerate(self.nets):
            for s,net in enumerate(pair):
                h=native_latent(net,z,a).numpy().astype(float)@d["pred"][t,s]
                h-=native_latent(net,ref,a).numpy().astype(float)@d["ref"][t,s]
                x+=(2*s-1)*.5*(h@net.readout.weight.detach().numpy().astype(float).T)
        return x


def main(root,hist):
    torch.set_num_threads(1)
    source=root/"iris"/"development.json"
    lock=json.loads(source.read_text())
    d=read(SimpleNamespace(annotation=hist/"GSE289836_barcode_mappings_true_annotated.csv.gz",
                           counts=hist/"iris_condition_counts.npz"))
    folder=root/"iris"/"compiled"
    folder.mkdir(exist_ok=True)
    errors=[]
    for ix,dec in lock["folds"].items():
        held=dec["test"]
        train=[g for g in d["linked"] if g not in held]
        f=Fold(d,train)
        m=BranchTransition(f,source.parent/"fits"/"_".join(map(str,held)))
        weights=compile_head(m,dec["path"])
        # Unseen-prefix initialization and measured restart in fold-specific coordinates.
        mid=np.array([f.y[d["mid"][g]] for g in train])
        center=mid.mean(0)
        _,_,vt=np.linalg.svd(mid-center,full_matrices=False)
        scale=np.maximum(((mid-center)@vt[:4].T).std(axis=0),.03)
        encoded=(mid-center)@vt[:4].T/scale
        first=d["first"][train]
        fc=first.mean(0)
        w=ridge_coef(first-fc,encoded-encoded.mean(0),np.ones(len(train)),1.)
        weights.update(genes=f.genes,mid_center=center,mid_basis=vt[:4].T/scale,
                       first_center=fc,first_coef=w,first_offset=encoded.mean(0),selection_sha=sha(source))
        file=folder/f"fold_{ix}.pt"
        torch.save(weights,file)
        runner=ExportedStep(torch.load(file,map_location="cpu",weights_only=False))
        idx=np.concatenate([d["ends"][g] for g in held])
        for label,z in (("open",m.z),("measured",f.z["measured"])):
            fast=runner(z[m.group[idx]],m.a[idx])
            slow=m.predict(dec["path"],SPECS,z,label)[idx]
            errors.append(float(np.max(np.abs(fast-slow))))
        z=(d["first"][held]-fc)@w+encoded.mean(0)
        errors.append(float(np.max(abs(z-f.z["open"][held]))))
    assert max(errors)<2e-7,errors
    save(folder/"audit.json",dict(max_abs_error=max(errors),hashes={p.name:sha(p) for p in folder.glob("*.pt")}))

if __name__=="__main__":
    main(*(Path(k) for k in sys.argv[1:]))
