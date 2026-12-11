"""Verify raw identities, one well/reference, holdouts, weight replay and scalar scores."""
import argparse
import json
import platform
import h5py
import numpy as np
import scipy
import sklearn
from rdkit import rdBase
from calibration import gains, step
from endpoints import model_for
from prepare import CU, GEO, HERE, JE, ROOT, SCI, cat, digest
from run import SEED, Transition, actions, macro, mean_by, predict, rmse, torch, z

def read_json(name):
    return json.loads((HERE/name).read_text())

def raw_well(d):
    lab=d['labels'][0]
    with h5py.File(SCI) as f:
        shared=np.ones(len(f['obs/time']),dtype=bool)
        for name,value in zip(['cell_line','replicate','plate'],lab[:3]):
            shared&=np.asarray(cat(f,'obs/'+name)==value)
        shared&=f['obs/time'][:]==float(lab[3])
        treatment=np.asarray(cat(f,'obs/perturbation'))
        dose=f['obs/dose_value'][:]
        well=np.asarray(cat(f,'obs/well'))
        group=[np.flatnonzero(shared&(treatment==lab[4])&(dose==float(lab[5]))&(well==lab[6])),
               np.flatnonzero(shared&(treatment=='control')&(dose==0))]
        axis=np.asarray(cat(f,'var/ensembl_id'),dtype=str)
        lookup=np.full(len(axis),-1)
        for j,g in enumerate(d['genes']):
            col=np.flatnonzero(axis==g).item()
            assert f['var/gene_symbol'].asstr()[col]==d['symbols'][j]
            lookup[col]=j
        ptr=f['X/indptr'][:]
        vals=f['X/data'];ids=f['X/indices']
        errors=[]
        for rows,expected,num in zip(group,[d['target'][0],d['source'][0]],[d['count'][0],d['reference_cells'][0]]):
            assert len(rows)==num
            vec=[]
            for row in rows:
                sl=slice(ptr[row],ptr[row+1])
                entries=vals[sl].astype(float)
                features=lookup[ids[sl]]
                sel=features>=0
                count=np.bincount(features[sel],weights=entries[sel],minlength=64)
                vec.append(np.log1p(1e4*count/entries.sum()))
            err=float(np.max(np.abs(np.mean(vec,axis=0)-expected)))
            assert err<1e-6
            errors.append(err)
    return dict(treated_cells=len(group[0]),vehicle_cells=len(group[1]),max_abs_errors=errors)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--artifacts-only',action='store_true',help='Replay exported artifacts without original study files.')
    args=cli.parse_args()
    d=np.load(HERE/'panel.npz',allow_pickle=False)
    assert all(d[k].dtype.kind!='O' for k in d)
    data=read_json('data.json')
    main=read_json('stage12.json')
    endpoints=read_json('endpoints.json')
    cal=read_json('calibration.json')
    assert digest(HERE/'PROTOCOL.md')==data['protocol_sha256']==main['protocol_sha256']==endpoints['protocol_sha256']
    assert digest(HERE/'sequence-calibration-protocol.md')==cal['protocol_sha256']
    assert digest(HERE/'panel.npz')==data['panel_sha256']
    if not args.artifacts_only:
        for raw,expected in data['source_hashes'].items():
            assert digest(ROOT/raw.replace('\\','/'))==expected
    for f,expected in endpoints['weight_hashes'].items():
        assert digest(HERE/f)==expected
    chem=d['chemicals'];key=d['drug'];labs=d['labels']
    assert set(d['geo_key']).isdisjoint(chem)
    if not args.artifacts_only:
        portable=np.load(HERE/'development-input.npz')
        for prefix,source in [('cu',CU),('je',JE),('geo',GEO)]:
            src=np.load(source)
            axis=src['gene']
            assert all(np.sum(axis==g)==1 for g in d['genes'])
            if prefix!='geo':
                cols=[np.flatnonzero(axis==g).item() for g in d['genes']]
                np.testing.assert_array_equal(portable[prefix+'_mean'],src['mean'][:,:,cols])
                for name in (['cells','split','unit','experiment'] if prefix=='cu' else ['counts','unit','donor']):
                    np.testing.assert_array_equal(portable[prefix+'_'+name],src[name])
    assert len(set(chem))==120 and len(set(d['genes']))==64
    raw=None
    if not args.artifacts_only:
        g=np.load(GEO)
        cols=[np.flatnonzero(g['gene']==i).item() for i in d['genes']]
        np.testing.assert_allclose(d['geo'],np.log1p(g['tpm'][:,:,cols]),rtol=0,atol=0)
        raw=raw_well(d)
        manifest=ROOT/'research/v4/r3_followup/observational/evidence/observed_summary.json'
        assert digest(manifest)==main['stage1']['donor_audit']['cuomo_manifest_sha256']
    sets=[set(main['stage1']['donor_audit']['kept_donors'][k]) for k in ['train','val','test']]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    h=np.load(HERE/'heldout-rna.npz')
    x,y=z(d['source']),z(d['target'])
    np.testing.assert_array_equal(h['y'],y)
    lookup=dict(zip(chem,range(len(chem))))
    ix=np.array([lookup[k] for k in key])
    fold=ix%5
    np.testing.assert_array_equal(h['fold'],fold)
    a=actions(d['fp'][ix],labs[:,5].astype(float),labs[:,3].astype(float))
    max_error=0.
    for k in range(5):
        te,va=fold==k,fold==(k+1)%5
        tr=~(te|va)
        assert not (set(key[tr])&set(key[te]) or set(key[va])&set(key[te]) or set(key[tr])&set(key[va]))
        for name in ['scratch','transfer']:
            pred=predict(model_for(k,name),x[te],a[te])
            err=float(np.max(np.abs(pred-h[name][te])))
            assert err<1e-6
            max_error=max(max_error,err)
    for n,v in main['scores'].items():
        np.testing.assert_allclose(macro(h[n],y,key),v['overall'],rtol=1e-6)
    c=np.load(HERE/'chronology.npz');dc=np.load(HERE/'chronology-direct.npz')
    for n,v in endpoints['chronology']['macro_rmse'].items():
        np.testing.assert_allclose(macro(c[n],c['y'],c['keys']),v)
    np.testing.assert_allclose(macro(dc['pred'],c['y'],c['keys']),cal['chronology_direct']['macro_rmse'])
    f=np.load(HERE/'functional-test.npz')
    for n,v in endpoints['prism']['scores'].items():
        np.testing.assert_allclose(np.sqrt(np.mean(list(mean_by((f[n]-f['label'])**2,f['drug']).values()))),v['drug_equal_rmse'])
    s=np.load(HERE/'sequence-test.npz');sc=np.load(HERE/'sequence-calibrated.npz')
    for ss,scores in [(s,endpoints['geo']['score']),(sc,cal['sequence']['scores'])]:
        for n,v in scores.items():
            err=rmse(ss[n],ss['y'][None]).mean((0,1))
            np.testing.assert_allclose(err,[v['withdraw'],v['sequential']],rtol=1e-6)
    # Replace held-out destinations before reproducing each calibrated open-loop path.
    geo=z(d['geo']);b1=actions(d['geo_fp'][:1],[2000],[72]);b0=actions(np.zeros((1,128)),[0],[72]);b2=actions(d['geo_fp'][1:],[10000],[72])
    aa=np.vstack((b1,b0,b2))
    for item in cal['sequence']['parameters']:
        k=item['fold'];n=item['model'];t=item['test_number']-1
        assert t!=item['train_number']-1
        if n=='random':
            torch.manual_seed(SEED)
            model=Transition(64,387).eval()
        else:
            model=model_for(k,n)
        replaced=geo.copy();replaced[t,1:]=1e3
        theta=gains(model,replaced[1-t,[0,1,1]],aa,replaced[1-t,1:])
        np.testing.assert_allclose(theta,item['shared'],rtol=1e-8)
        mid=z(step(model,replaced[t,:1],b1,theta))
        out=np.vstack([step(model,mid,b,theta) for b in [b0,b2]])
        np.testing.assert_allclose(out,sc[n+'_open'][k,t],rtol=1e-7)
    fid=np.unique(f['drug'])
    rng=np.random.default_rng(67)
    reselect=rng.integers(0,len(fid),size=(1000,len(fid)))
    by_drug={n:np.array([((f[n][f['drug']==k]-f['label'][f['drug']==k])**2).mean() for k in fid]) for n in ['transfer_rna','scratch_rna','structure']}
    pairs={}
    for other in ['scratch_rna','structure']:
        delta=np.sqrt(by_drug['transfer_rna'][reselect].mean(1))-np.sqrt(by_drug[other][reselect].mean(1))
        pairs[other]=np.quantile(delta,[.025,.975]).tolist()
    receipt=dict(status='passed',pre_registered_rounds=10,additional_protocols=1,
                 raw_well_check=raw,heldout_weight_replay_max_abs=max_error,invariant_heldout_destination_mutations=30,
                 primary_folds=5,distinct_test_drugs=len(set(key)),tested_wells=len(key),
                 globally_disjoint_development_donors=[len(s) for s in sets],functional_paired_rmse_difference_intervals=pairs,
                 raw_inputs_sha256=0 if args.artifacts_only else len(data['source_hashes'])+1,matched_model_hashes=len(endpoints['weight_hashes']),
                 versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                               sklearn=sklearn.__version__,torch=torch.__version__,rdkit=rdBase.rdkitVersion,h5py=h5py.__version__))
    if not args.artifacts_only:
        (HERE/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    main()
