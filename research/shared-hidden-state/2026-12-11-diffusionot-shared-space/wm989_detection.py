"""Frozen-clone evaluation of distribution readouts on real six-arm detection."""
from hashlib import sha1,sha256
import gzip
import io
import json

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn

from larry_expression import HERE,MARKERS,RangeReader


BASE="https://raw.githubusercontent.com/hagai-tyty/Cellular-Outcomes-of-Perturbations/main/results/"
BLOBS={"stage22_wm989_naive_cells.csv":"bf16dede814914c73030022423a47ec1772619f2",
       "stage22_wm989_clone_treatment.csv":"08751c02723bb9d4807144d5a6e49a7a599bfe61",
       "stage22_wm989_benchmark_manifest.json":"b9601928f2536b54ea859a3e96797d7c0252d5d6"}
MELANOMA="""MITF AXL SOX10 NGFR MLANA TYR DCT PMEL S100B CD44 NT5E EGFR KRT8
KRT18 KRT19 EPCAM VIM FN1 JUN FOS ZEB1 ZEB2 ATF4 HIF1A NQO1 DDIT3
MKI67 TOP2A PCNA FBXO5 BIRC5 CDKN1A MYC BCL2 MCL1 GPX4 ALDH1A1
GAPDH MALAT1 ACTB VDAC1 SLC7A11 IFITM1 ISG15 STAT1 IRF1 ITGA6""".split()
torch.set_num_threads(1)


def get(url):
    for attempt in range(3):
        try:
            r=requests.get(url,timeout=(14,35))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt==2:
                raise


def pinned(filename):
    data=get(BASE+filename)
    actual=sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if actual!=BLOBS[filename]:
        raise ValueError(f"Published {filename} differs from pinned Git object")
    return data


def source_filename(gsm,suffix):
    phase=int(gsm[-4:])-2998
    return f"{gsm}_Naive{phase}_filtered_{suffix}.gz"


def source(gsm,name,manifest):
    entry=dict(manifest[name])
    folder=gsm[:-3]+"nnn"
    entry["url"]=f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{folder}/{gsm}/suppl/{name}"
    return entry


def verified(entry):
    data=get(entry["url"])
    if len(data)!=entry["bytes"] or sha256(data).hexdigest()!=entry["sha256"]:
        raise ValueError("Official GEO input digest mismatch")
    return gzip.decompress(data)


def build_expression(cells,source_files):
    present={}
    for gsm,sample in cells.groupby("gsm",sort=True):
        feature_entry=source(gsm,source_filename(gsm,"features.tsv"),source_files)
        feature=pd.read_csv(io.BytesIO(verified(feature_entry)),sep="\t",header=None,
                            names=["id","symbol","type"],dtype=str)
        present[gsm]=feature
    symbols={g.upper() for g in (*MARKERS,*MELANOMA)}
    identity={}
    for gsm,f in present.items():
        g=f[f["type"]=="Gene Expression"]
        count=g["symbol"].str.upper().value_counts()
        valid=g[g["symbol"].str.upper().isin(symbols & set(count[count==1].index))]
        single=dict(zip(valid["symbol"].str.upper(),valid["id"]))
        identity=single if not identity else {s:i for s,i in identity.items() if single.get(s)==i}
    genes=sorted(identity)
    assert len(genes)>=40
    matrix=np.zeros((len(cells),len(genes)),dtype=np.float64)
    for gsm,sample in cells.groupby("gsm",sort=True):
        bar_entr=source(gsm,source_filename(gsm,"barcodes.tsv"),source_files)
        barcodes=np.array(verified(bar_entr).decode("utf8").splitlines())
        columns=sample.expression_column_index.to_numpy(int)-1
        np.testing.assert_array_equal(barcodes[columns],sample.expression_barcode.to_numpy())
        retained=np.full(len(barcodes),-1,dtype=int)
        retained[columns]=np.arange(len(sample))
        feature=present[gsm]
        use_gene=(feature["type"]=="Gene Expression").to_numpy()
        target={identity[s]:j for j,s in enumerate(genes)}
        index=np.array([target.get(s,-1) for s in feature["id"]])
        depth=np.zeros(len(sample),dtype=float)
        data=np.zeros((len(sample),len(genes)),dtype=float)
        entry=source(gsm,source_filename(gsm,"matrix.mtx"),source_files)
        records=0
        with RangeReader(entry,jobs=4,chunk_size=4*2**20) as raw:
            with gzip.GzipFile(fileobj=io.BufferedReader(raw),mode="rb") as buf:
                line=buf.readline()
                while line.startswith(b"%"):line=buf.readline()
                dimensions=tuple(map(int,line.split()))
                assert dimensions[:2]==(len(feature),len(barcodes))
                for b in pd.read_csv(buf,sep=r"\s+",header=None,names=["gen","cell","v"],
                                     dtype={"gen":"int32","cell":"int32","v":"int32"},chunksize=600000):
                    which=retained[b.cell.to_numpy()-1]
                    g=b.gen.to_numpy()-1
                    count=b.v.to_numpy()
                    records+=len(g)
                    mask=(which>=0)&use_gene[g]
                    depth+=np.bincount(which[mask],weights=count[mask],minlength=len(depth))
                    col=index[g]
                    good=mask&(col>=0)
                    data[which[good],col[good]]=count[good]
            assert records==dimensions[-1] and raw.hash.hexdigest()==entry["sha256"]
        assert (depth>0).all()
        matrix[sample.index]=np.log1p(1e4*data/depth[:,None])
        print(gsm, "verified input and clone barcode columns",flush=True)
    return matrix,genes


def make_design(expression,cell_to_clone,train,dim):
    x=expression[train[cell_to_clone]]
    m=x.mean(0)
    scale=np.maximum(x.std(0),.3)
    fit=(x-m)/scale
    eig,b=np.linalg.eigh(fit.T@fit)
    z=((expression-m)/scale)@b[:,-dim:]
    return z/np.maximum(np.sqrt(eig[-dim:]/len(x)),.1)


def mean_by(z,index,n):
    sums=np.zeros((n,z.shape[1]))
    np.add.at(sums,index,z)
    return sums/np.bincount(index,minlength=n)[:,None]


def fit(z,cell_index,count,y,train,mixture,delta=None):
    d=z.shape[1]
    train_rows=np.flatnonzero(train)
    test_rows=np.flatnonzero(~train)
    map_row=np.full(len(count),-1,dtype=int)
    map_row[train_rows]=np.arange(len(train_rows))
    local=map_row[cell_index]
    opt_cells=local>=0
    group=torch.as_tensor(local[opt_cells])
    source=torch.as_tensor(z[opt_cells],dtype=torch.float32)
    counts=torch.as_tensor(count[train_rows],dtype=torch.float32)
    means=mean_by(z,cell_index,len(count))
    centered_log=(np.log1p(count)-np.log1p(count[train]).mean())/max(np.log1p(count[train]).std(),.2)
    abundance=torch.as_tensor(centered_log,dtype=torch.float32)[:,None]
    base=torch.as_tensor(means,dtype=torch.float32)
    target=torch.as_tensor(y[train],dtype=torch.float32)
    torch.manual_seed(54668)
    model=nn.Linear(d+1,y.shape[1])
    optim=torch.optim.Adam(model.parameters(),lr=.025)
    for _ in range(400):
        if mixture:
            raw=torch.sigmoid(model(torch.cat((source,abundance[train_rows][group]),1)))
            pred=torch.zeros_like(target).index_add_(0,group,raw)/counts[:,None]
        else:
            pred=torch.sigmoid(model(torch.cat((base[train_rows],abundance[train_rows]),1)))
        loss=nn.functional.binary_cross_entropy(pred,target)+.003*model.weight.square().sum()/y.shape[1]
        optim.zero_grad()
        loss.backward()
        optim.step()

    def eval_data(zin):
        with torch.no_grad():
            if not mixture:
                return torch.sigmoid(model(torch.cat((base[test_rows],abundance[test_rows]),1))).numpy()
            seen=torch.as_tensor(zin,dtype=torch.float32)
            pred=torch.sigmoid(model(torch.cat((seen,abundance[cell_index]),1))).numpy()
            return mean_by(pred,cell_index,len(count))[test_rows]
    pred=eval_data(z)
    return pred,eval_data(delta) if delta is not None else None


def swap_distributions(z,index,n,test):
    altered=z.copy()
    mean=mean_by(z,index,len(n))
    residual=z-mean[index]
    for count in np.unique(n[test]):
        ids=np.flatnonzero(test&(n==count))
        if len(ids)<2 or count<2:
            continue
        for focus,donor in zip(ids,np.roll(ids,1)):
            altered[index==focus]=mean[focus]+residual[index==donor]
    np.testing.assert_allclose(mean_by(altered,index,len(n)),mean,atol=1e-12)
    return altered


def metrics(y,p):
    mixed=(y.min(1)<y.max(1))
    gap=p[:,:,None]-p[:,None,:]
    pairs=(y[:,:,None]>y[:,None,:])[mixed]
    order=((gap[mixed]>0)+.5*(gap[mixed]==0))
    wins=(order*pairs).sum((1,2))/pairs.sum((1,2))
    return dict(brier=float(np.mean((y-p)**2)),within_clone_auc=float(wins.mean()),mixed=int(mixed.sum()))


def main():
    cells=pd.read_csv(io.BytesIO(pinned("stage22_wm989_naive_cells.csv")))
    table=pd.read_csv(io.BytesIO(pinned("stage22_wm989_clone_treatment.csv")))
    mf=json.loads(pinned("stage22_wm989_benchmark_manifest.json"))
    expression,genes=build_expression(cells,{e["name"]:e for e in mf["source_files"]})
    real=table.pivot(index="clone_id",columns="treatment",values="detected_post")
    y=real.to_numpy(dtype=float)
    fid=table.groupby("clone_id")["outer_fold"]
    assert (fid.nunique()==1).all() and table.treatment_sample_available.all()
    fold_id=fid.first().reindex(real.index).to_numpy()
    index=real.index.get_indexer(cells.clone_id)
    assert (index>=0).all() and (cells.outer_fold.to_numpy()==fold_id[index]).all()
    count=np.bincount(index,minlength=len(y))
    prefixes=("abundance","mean2","distribution2","distribution2_swap","mean12")
    candidates={m:np.zeros_like(y) for m in prefixes}
    for fold in np.unique(fold_id):
        train=fold_id!=fold
        z=make_design(expression,index,train,12)
        core=z[:,-2:]
        swapped=swap_distributions(core,index,count,~train)
        candidates["abundance"][~train],_=fit(core[:,:0],index,count,y,train,False)
        candidates["mean2"][~train],_=fit(core,index,count,y,train,False)
        candidates["mean12"][~train],_=fit(z,index,count,y,train,False)
        candidates["distribution2"][~train],candidates["distribution2_swap"][~train]=fit(
            core,index,count,y,train,True,swapped)
        print(f"clone fold {fold} done",flush=True)
    compare={m:dict(all=metrics(y,p),multi_cell=metrics(y[count>=2],p[count>=2]),
                    by_fold={str(k):metrics(y[fold_id==k],p[fold_id==k]) for k in np.unique(fold_id)})
             for m,p in candidates.items()}
    rec=dict(source_blobs=BLOBS,genes=genes,clones=len(y),start_cells=len(expression),
             two_or_more_cells=int(sum(count>=2)),treatments=real.columns.tolist(),metrics=compare)
    (HERE/"wm989_detection_scores.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
