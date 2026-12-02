"""Official version-pinned bounded Census RNA slice."""
import json
from pathlib import Path

import cellxgene_census
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"2026-12-01-predictive-state"
genes=[name.split("_")[0] for name in json.loads((OLD/"panel.json").read_text())["features"]]
with cellxgene_census.open_soma(census_version="2025-11-08") as census:
    experiment=census["census_data"]["homo_sapiens"]
    obs=experiment.obs.read(coords=(slice(0,500000),),
        value_filter="is_primary_data == True and tissue_general == 'lung'",
        column_names=["soma_joinid","dataset_id","donor_id","assay","tissue","raw_sum"]).concat().to_pandas()
    obs=obs.sort_values("soma_joinid").head(1888)
    if len(obs)<128:raise ValueError("Bounded slice lacks enough lung cells")
    datasets=census["census_info"]["datasets"].read().concat().to_pandas()
    datasets=datasets[datasets.dataset_id.isin(obs.dataset_id)]
    if datasets.astype(str).apply(lambda col:col.str.contains("Cuomo|Jerber",case=False)).any().any():
        raise ValueError("Excluded source-study overlap")
    adata=cellxgene_census.get_anndata(census,"Homo sapiens",obs_coords=obs.soma_joinid.to_numpy(),
        var_value_filter="feature_id in "+repr(genes),
        obs_column_names=["soma_joinid","dataset_id","donor_id","assay","tissue","raw_sum"],
        var_column_names=["feature_id"])
    order=[list(adata.var.feature_id).index(gene) for gene in genes]
    raw=adata.X[:,order].toarray()
    values=np.log1p(raw/adata.obs.raw_sum.to_numpy()[:,None]*1e4)
    np.savez_compressed(HERE/"lung-soma.npz",expression=values,genes=genes,
                        joinid=adata.obs.soma_joinid.to_numpy(),dataset=adata.obs.dataset_id.to_numpy(dtype=str))
    adata.obs.to_csv(HERE/"lung-soma-obs.csv",index=False)
    datasets.to_csv(HERE/"lung-soma-datasets.csv",index=False)
    (HERE/"lung-soma-receipt.json").write_text(json.dumps(dict(version="2025-11-08",cells=len(values),
        modality="static human lung RNA raw counts",normalization="log1pCP10k using all-feature raw_sum",
        genes=genes,filter="is_primary_data=True;lung;joinid<=500000"),indent=2)+"\n")
