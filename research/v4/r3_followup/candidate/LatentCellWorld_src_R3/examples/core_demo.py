"""Deterministic numerical example, not a biological benchmark."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from lcw_mechanism import PopulationState, population_moments
from lcw_mechanism.evaluation.distribution import EvaluationSpec, evaluate_populations
from lcw_mechanism.world.identifiability import residual_rank_certificate

a=np.array([[1.,1.],[1.,1.]])
b=np.array([[.2,1.8],[1.8,.2]])
ma,mb=population_moments(a),population_moments(b)
np.testing.assert_allclose(ma.mean,mb.mean)
assert not np.allclose(ma.covariance,mb.covariance)
train=np.array([[0.,0.],[1.,2.],[2.,1.],[3.,3.]])
spec=EvaluationSpec.fit_training(train,training_id="synthetic-demo-only",n_projections=8)
result=evaluate_populations(a,b,spec=spec)
assert result["metrics"]["mean_rmse"]==0
assert result["metrics"]["energy_v"]>0
rank=residual_rank_certificate(np.ones((10,2)),np.ones((10,1)))
assert rank["residual_rank"]==0
print({"same_mean":True,"different_covariance":True,
       "mean_rmse":result["metrics"]["mean_rmse"],
       "energy_v":result["metrics"]["energy_v"],
       "mechanism_rank_after_nuisance":rank["residual_rank"]})
