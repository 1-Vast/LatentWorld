"""Framework-independent adapter for a TRAIN-frozen encoder or program map.

encode accepts [N,G] normalized expression and returns [N,K]. It may call a
frozen v5/SE encoder, fixed ProgramProjector, or a train-fitted linear map. This
adapter assumes no exact historical v5 API and imports no original repository.
"""
from __future__ import annotations
import numpy as np
from lcw_mechanism.world.state import finite_array, population_moments
from .archive import write_archive


def export_unpaired_population_summaries(source_populations, target_populations,
        *, encode, actions, reference_actions, manifest, npz_path, manifest_path,
        contexts=None, spatial_cross=None):
    """Each source/target LIST pair shares an experimental condition, not cells.

    Different cell counts are explicitly allowed. Cell weights/abundance recovery
    are not assumed. Supply one common measured RNA panel and freeze encode using
    training information only. Whole-library normalization occurs upstream.
    """
    if not source_populations or len(source_populations)!=len(target_populations):
        raise ValueError("Aligned experimental population records required")
    source_means=[];covs=[];target_means=[];source_rna=[];target_rna=[]
    g=len(manifest["expression_genes"])
    k=len(manifest["coordinate_features"])
    for source,target in zip(source_populations,target_populations):
        x,y=finite_array(source,ndim=2),finite_array(target,ndim=2)
        if x.shape[1]!=g or y.shape[1]!=g or (x<0).any() or (y<0).any():
            raise ValueError("Common measured nonnegative expression panel required; missing is not zero")
        z0,z1=finite_array(encode(x),ndim=2),finite_array(encode(y),ndim=2)
        if z0.shape!=(len(x),k) or z1.shape!=(len(y),k):
            raise ValueError("Encoder must preserve rows and the frozen coordinate definition")
        moments=population_moments(z0)
        source_means.append(moments.mean);covs.append(moments.covariance)
        target_means.append(z1.mean(0));source_rna.append(x.mean(0));target_rna.append(y.mean(0))
    arrays={"source_mean":np.asarray(source_means),"source_covariance":np.asarray(covs),
            "target_mean":np.asarray(target_means),"source_rna_mean":np.asarray(source_rna),
            "target_rna_mean":np.asarray(target_rna),"action":np.asarray(actions),
            "reference_action":np.asarray(reference_actions)}
    if contexts is not None:arrays["contexts"]=np.asarray(contexts)
    if spatial_cross is not None:arrays["spatial_cross"]=np.asarray(spatial_cross)
    return write_archive(npz_path,manifest_path,arrays,manifest)
