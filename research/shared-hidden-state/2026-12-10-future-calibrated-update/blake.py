"""Prepare author-counted human bulk RNA nodes for frozen endoderm transport."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from src.world.data import GeneStats
from src.world.training import load_world, read


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    parent_hash = digest(args.parent)
    if parent_hash != '3eb4008e2ff2f897d67a4a51d506bcc4fd1208d7cc1c714d04f961537465db0e':
        raise ValueError('Unexpected Tabula pilot checkpoint')
    metadata = {}
    for section in (args.data/'samples.soft').read_text().split('^SAMPLE = ')[1:]:
        accession = section.splitlines()[0]
        fields = dict(re.findall(r'^!Sample_(title|organism_ch1) = ([^\r\n]+)',section,re.M))
        donor = re.search(r'^!Sample_characteristics_ch1 = cell line: ([^\r\n]+)',section,re.M)
        if fields['organism_ch1'] == 'Homo sapiens':
            metadata[fields['title']] = (accession,donor.group(1))
    counts = pd.read_csv(args.data/'counts.txt.gz',sep='\t',index_col=0)
    names = [k for k in counts if k in metadata and k != 'H1B_D0']
    if len(metadata)!=32 or len(names)!=31 or counts.index.has_duplicates:
        raise ValueError('Unexpected human samples or duplicate Ensembl identifiers')
    group, hours, donors = [],[],[]
    for name in names:
        g, day = name.split('_D')
        group.append(g)
        hours.append(int(day)*24)
        donors.append(metadata[name][1])
    if len(set(donors))!=6 or len(set(group))!=8 or len(set(zip(group,hours)))!=31:
        raise ValueError('Human donor and culture identifiers do not match the author design')
    checkpoint = read(str(args.parent),'cpu')
    genes = np.asarray(checkpoint['schema']['feature_names'],dtype=str)
    index = counts.index.get_indexer(genes)
    measured = index>=0
    values = counts[names].to_numpy(dtype=np.float64).T
    library = values.sum(axis=1)
    if not (np.isfinite(values).all() and values.min()>=0 and library.min()>0):
        raise ValueError('Invalid author count libraries')
    rna = np.full((len(names),len(genes)),np.nan)
    rna[:,measured] = np.log1p(values[:,index[measured]]*(10000/library[:,None]))
    model = load_world(checkpoint,args.device).eval()
    stats = GeneStats(**checkpoint['stats'])
    x = torch.tensor(np.nan_to_num(rna),device=args.device,dtype=torch.float32)[:,None,:]
    observe = torch.as_tensor(measured,device=args.device).expand_as(x)
    bag = dict(x=stats.transform(x,observe), observed=observe, valid=torch.ones(x.shape[:2],dtype=torch.bool,device=args.device))
    with torch.inference_mode():
        native = model.state_mean(model.initial_state(bag)).cpu().numpy()
    if native.shape != (len(names),24) or not np.isfinite(native).all():
        raise ValueError('Unexpected native checkpoint output')
    args.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.out/'nodes.npz', feature_names=genes, rna=rna, observed=measured,native=native,
                        node_id=np.array(names),group_id=np.array(group),donor_id=np.array(donors),
                        hours=np.array(hours),study=np.array('Blake_GSE98411'),parent_sha256=np.array(parent_hash))
    coverage={}
    with np.load(args.previous/'capacity/weights.npz') as w:
        coverage['missing_shared_inputs']=int(np.sum(~measured[w['shared_axes']]))
        coverage['source_common_inputs']=len(w['shared_axes'])
    for name in ('original','nonmt'):
        with np.load(args.previous/'panel_control'/name/'weights.npz') as w:
            coverage[name+'_observed']=measured[w['panel_indices']].tolist()
    result=dict(counts_sha256=digest(args.data/'counts.txt.gz'),soft_sha256=digest(args.data/'samples.soft'),
                parent_sha256=parent_hash,node_sha256=digest(args.out/'nodes.npz'),observed=int(measured.sum()),
                study='GSE98411',groups=sorted(set(group)),donors=len(set(donors)),node_count=len(names),
                excluded='H1B_D0 (author-reported outlier)',archive_rows=len(counts),coverage=coverage,
                normalization='log1p(10000 * gene count / sum of all author-reported orthologous metaexon counts in this library)',
                unit='one bulk library as a single expression vector, not a measured single cell')
    (args.out/'blake_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(coverage))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','out','parent','previous'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    prepare(parser.parse_args())
