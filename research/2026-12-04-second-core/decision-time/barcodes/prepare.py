"""Rebuild clonal gDNA sampling frequencies from author-mapped technical libraries."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import zlib
import numpy as np
import pandas as pd


ACTIONS = ["Cis", "CoCl2", "DabTram"]
ORDER = ["FirstSample", *ACTIONS, *(f+"to"+a for f in ACTIONS for a in ACTIONS)]
SPIKES = {"Lin413102","Lin236236","Lin196617","Lin305777","Lin312030","Lin390707"}


def label(name):
    code = re.search(r"AJF009_(.+?)_gDNA", name)[1]
    return re.sub(r"_\d+$", "", code).replace("FirstSample1","FirstSample")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode", choices=["primary","pooled","available"])
    args=parser.parse_args()
    manifest=json.loads(Path("source-index.json").read_text())["entries"]
    groups={g:[r for r in manifest if label(r["name"]) == g] for g in ORDER}
    assert all(groups.values())
    if args.mode == "primary":
        groups={g:[min(v,key=lambda r:("run3" in r["name"],len(r["name"]),r["name"]))] for g,v in groups.items()}
    if args.mode == "available":
        groups={g:[r for r in rows if any(Path(r["name"]+s).is_file() for s in (".member",".column.z"))]
                for g,rows in groups.items()}
    ref=pd.read_csv("FeatureReference_filtered.csv",usecols=["name","sequence"])
    assert not ref.sequence.duplicated().any() and not ref.name.duplicated().any()
    genes=ref.name.to_numpy();loc=pd.Series(np.arange(len(ref)),index=ref.sequence)
    valid=~ref.name.isin(SPIKES).to_numpy()
    assert (~valid).sum()==6
    counts=np.zeros((len(ORDER),len(ref)),np.int64)
    checks=[]
    sample=next(Path(".").glob("*.member")).read_bytes()
    f0,e0=struct.unpack_from("<HH",sample,26)
    template=zlib.decompress(sample[30+f0+e0:],-15)
    prefixes=[line.rpartition(b"\t")[0]+b"\t" for line in template.splitlines()]
    for i,g in enumerate(ORDER):
        for r in groups[g]:
            source=Path(r["name"]+".member")
            if source.exists():
                data=source.read_bytes();fn,extra=struct.unpack_from("<HH",data,26)
                payload=zlib.decompress(data[30+fn+extra:],wbits=-15)
            else:
                col=zlib.decompress(Path(r["name"]+".column.z").read_bytes()).splitlines(keepends=True)
                assert len(col)==len(prefixes)
                payload=b"".join(pre+c for pre,c in zip(prefixes,col))
            assert len(payload)==r["size"] and zlib.crc32(payload)==r["crc"]
            tab=pd.read_csv(io.BytesIO(payload),sep="\t",header=None,names=["barcode","reads"])
            nonzero=tab[tab.reads>0]
            dest=loc.reindex(nonzero.barcode.str[16:]).to_numpy()
            ok=np.isfinite(dest)
            np.add.at(counts[i],dest[ok].astype(int),nonzero.reads.to_numpy()[ok])
            checks.append(dict(file=r["name"],source_bytes=len(payload),matched_reads=int(nonzero.reads.to_numpy()[ok].sum()),
                               all_reads=int(nonzero.reads.sum()),crc32=r["crc"]))
    doc={"source":"Figshare article 25024466 version 1, official starcode_outputs.zip and FeatureReference_filtered.csv",
         "technical_files":len(checks), "counts_per_biological_condition":{k:len(v) for k,v in groups.items()},
         "reference_md5":hashlib.md5(Path("FeatureReference_filtered.csv").read_bytes()).hexdigest(),
         "spikes_removed":dict(zip(ORDER,counts[:,~valid].sum(1).tolist())),
         "sample_reads":dict(zip(ORDER,counts[:,valid].sum(1).tolist())),
         "nonzero":dict(zip(ORDER,(counts[:,valid]>0).sum(1).tolist())),
         "files":checks}
    assert doc["reference_md5"]=="53baf971538746f6240dc906c750fff5"
    retain=valid & np.any(counts>0,axis=0)
    np.savez_compressed("counts-"+args.mode+".npz",genes=genes[retain].astype(str),
                        labels=np.asarray(ORDER),reads=counts[:,retain])
    Path("source-"+args.mode+".json").write_text(json.dumps(doc,indent=2))


if __name__=="__main__":
    main()
