"""Build well-level matched controls and a common, labelled cross-assay RNA axis."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import h5py
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CU = ROOT / 'research/2026-12-01-server-rollout/inputs/cuomo.npz'
JE = ROOT / 'research/v5/r6_iterations/future/jerber_means.npz'
GEO = ROOT / 'research/2026-12-01-server-rollout/dynamics/gse306207_panel.npz'
SCI = ROOT / 'datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad'
PR = ROOT / 'datatset/PRISM-19Q4'
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128, includeChirality=True)
META = PR / 'primary-screen-replicate-collapsed-treatment-info.csv'
INFO = PR / 'primary-screen-cell-line-info.csv'
MATRIX = PR / 'primary-screen-replicate-collapsed-logfold-change.csv'
DONORS = ROOT / 'research/v4/r3_followup/observational/evidence/observed_summary.json'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def cat(f, key):
    group = f[key]
    return pd.Categorical.from_codes(group['codes'][:], group['categories'].asstr()[:])

def pack_development(genes):
    arrays={}
    records=json.loads(DONORS.read_text())['records']
    for prefix,path,fields in [('cu',CU,['cells','experiment','unit','split']),('je',JE,['counts','donor','unit'])]:
        source=np.load(path)
        cols=[np.flatnonzero(source['gene']==g).item() for g in genes]
        arrays[prefix+'_mean']=source['mean'][:,:,cols]
        for field in fields:
            arrays[prefix+'_'+field]=source[field]
        if prefix=='cu':
            assert [(r['experiment_id'],r['split'],r['unit_id']) for r in records]==list(zip(source['experiment'],source['split'],source['unit']))
            arrays['cu_donor']=np.array([r['donor_id'] for r in records])
    np.savez_compressed(HERE/'development-input.npz',genes=genes,cuomo_manifest_sha256=digest(DONORS),**arrays)

def normname(x):
    return re.sub(r'\s+', ' ', str(x).strip().lower())

def parent(s):
    for part in str(s).split(','):
        if not part.strip():
            continue
        mol = Chem.MolFromSmiles(part.strip())
        if mol is not None:
            return rdMolStandardize.ChargeParent(mol)
    return None

def structures(names, meta):
    official = {name: df for name, df in meta.groupby(meta.name.map(normname))}
    accepted = {}
    ids = {}
    receipts = []
    for name in names:
        aliases = [normname(name), normname(str(name).split(' (')[0])]
        aliases += [normname(a) for a in re.findall(r' \(([^()]+)\)', str(name))]
        records = [official[a] for a in sorted(set(aliases)) if a in official]
        if not records:
            continue
        rows = pd.concat(records).drop_duplicates('column_name')
        matches = {}
        for s in rows.smiles.dropna().unique():
            m = parent(s)
            if m is not None:
                matches[Chem.MolToInchiKey(m)] = m
        if len(matches) != 1:
            continue
        key, m = next(iter(matches.items()))
        accepted[name] = key
        ids[key] = m
        receipts.append(dict(sciplex=name, key=key, prism_names=sorted(rows.name.unique()),
                             smiles=Chem.MolToSmiles(m), prism_columns=sorted(rows.column_name)))
    return accepted, ids, receipts

def main():
    RDLogger.DisableLog('rdApp.warning')
    cu, je, geo = (np.load(p) for p in (CU, JE, GEO))
    meta = pd.read_csv(META)
    with h5py.File(SCI) as f:
        assert list(f['obs/dose_unit/categories'].asstr()[:]) == ['nM']
        axis = np.asarray(cat(f,'var/ensembl_id'),dtype=str)
        counts = Counter(axis)
        je_ids, geo_ids = set(je['gene']), set(geo['gene'])
        overlap = [g for g in cu['gene'] if counts[g] == 1 and g in je_ids and g in geo_ids]
        genes = np.array(overlap[:64])
        assert len(genes) == 64 and len(set(genes)) == 64
        cols = np.array([np.flatnonzero(axis == g).item() for g in genes])
        symbols = f['var/gene_symbol'].asstr()[:][cols].astype(str)
        obs = pd.DataFrame({k:cat(f,'obs/'+k) for k in ('cell_line','replicate','plate','well','perturbation')})
        obs['time'] = f['obs/time'][:]
        obs['dose'] = f['obs/dose_value'][:]
        accepted, ids, receipts = structures(obs.perturbation.cat.categories, meta)
        incl = obs.perturbation.isin(set(accepted)|{'control'}) & obs.time.isin([24,72]) & obs.dose.notna()
        rows = np.flatnonzero(incl)
        fields = ['cell_line','replicate','plate','time','perturbation','dose','well']
        labels, group = np.unique(obs.loc[incl,fields].to_numpy(dtype=str),axis=0,return_inverse=True)
        ptr = f['X/indptr'][:]
        data, indices = f['X/data'], f['X/indices']
        totals = np.zeros((len(labels),len(genes)))
        for start in range(0,len(ptr)-1,4096):
            end = min(start+4096,len(ptr)-1)
            i,j = rows.searchsorted([start,end])
            if i == j:
                continue
            p,q = ptr[[start,end]]
            block = csr_matrix((data[p:q],indices[p:q],ptr[start:end+1]-p),shape=(end-start,len(axis)))[rows[i:j]-start]
            lib = np.asarray(block.sum(1,dtype=float)).ravel()
            assert np.min(lib)>0
            np.add.at(totals,group[i:j],np.log1p(1e4*block[:,cols].toarray()/lib[:,None]))
        count = np.bincount(group)
    pack_development(genes)
    ref = {}
    for i,row in enumerate(labels):
        if row[4]=='control' and float(row[5])==0:
            ref.setdefault(tuple(row[:4]),[]).append(i)
    keep = [i for i,row in enumerate(labels) if row[4]!='control' and count[i]>=10 and tuple(row[:4]) in ref]
    reference_ids = [ref[tuple(row[:4])] for row in labels[keep]]
    source = np.stack([totals[ix].sum(0)/count[ix].sum() for ix in reference_ids])
    target = totals[keep]/count[keep,None]
    keys = np.array([accepted[row[4]] for row in labels[keep]])
    chemicals = sorted(set(keys),key=lambda k:hashlib.sha256(k.encode()).hexdigest())
    fingerprints = np.stack([FP.GetFingerprintAsNumPy(ids[k]) for k in chemicals])
    used = labels[keep]
    # Only same-name and same-parent official assay annotations can supply a label.
    info = pd.read_csv(INFO)
    matrix = pd.read_csv(MATRIX,index_col=0)
    screen_cols = {}
    for mark in receipts:
        select = meta[meta.column_name.isin(mark['prism_columns']) & (meta.screen_id=='HTS') & np.isclose(meta.dose,2.5)]
        for r in select.itertuples():
            m = parent(r.smiles)
            if m is not None and Chem.MolToInchiKey(m)==mark['key'] and r.column_name in matrix:
                screen_cols.setdefault(mark['key'],set()).add(r.column_name)
    functional = []
    for line in np.unique(used[:,0]):
        rownames = info[info.ccle_name.str.startswith(line+'_',na=False)].row_name
        for k,cc in sorted(screen_cols.items()):
            values = matrix.loc[matrix.index.isin(rownames),sorted(cc)].to_numpy()
            if np.isfinite(values).any():
                functional.append((line,k,float(np.nanmean(values))))
    for mark in receipts:
        mark['prism_hts_columns'] = sorted(screen_cols.get(mark['key'],[]))
    (HERE/'chemistry.json').write_text(json.dumps(receipts,indent=2)+'\n',encoding='utf8')
    geo_props = json.loads((HERE/'geo-pubchem.json').read_text())['PropertyTable']['Properties']
    geo_fps = []
    for prop in geo_props:
        mol = Chem.MolFromSmiles(prop['SMILES'])
        assert Chem.MolToInchiKey(mol) == prop['InChIKey']
        geo_fps.append(FP.GetFingerprintAsNumPy(mol))
    geo_col = [np.flatnonzero(geo['gene']==g).item() for g in genes]
    np.savez_compressed(HERE/'panel.npz',genes=genes,symbols=symbols,labels=used,count=count[keep],
                        source=source.astype('f4'),target=target.astype('f4'),drug=keys,
                        chemicals=chemicals,fp=fingerprints,geo=np.log1p(geo['tpm'][:,:,geo_col]),
                        geo_fp=geo_fps,geo_key=[p['InChIKey'] for p in geo_props],functional=np.array(functional,dtype=str),
                        reference_cells=[int(count[ix].sum()) for ix in reference_ids])
    audit=dict(source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [SCI,CU,JE,GEO,META,INFO,MATRIX]},
               eligible_feature_intersection=len(overlap),features=len(genes),named_input_drugs=len(obs.perturbation.cat.categories)-1,
               raw_cells=len(obs),eligible_cells=int(incl.sum()),input_wells=len(labels),matched_controls=len(ref),
               unmatched_treated_wells=sum(row[4]!='control' and tuple(row[:4]) not in ref for row in labels),
               used_wells=len(used),used_cells=int(count[keep].sum()),parent_drugs=len(chemicals),
               names_with_unique_parent=len(accepted),prism_labels=len(functional),source_proxy='cell-weighted same-line/replicate/plate/time controls',
               geo_identity_overlap=sorted(set(chemicals)&{p['InChIKey'] for p in geo_props}),
               wells_by_line_hour={'/'.join(k):v for k,v in Counter(map(tuple,used[:,[0,3]])).items()},
               protocol_sha256=digest(HERE/'PROTOCOL.md'),panel_sha256=digest(HERE/'panel.npz'))
    (HERE/'data.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    main()
