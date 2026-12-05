"""Training-only geometry of predictable midstate changes and downstream contrasts."""
import numpy as np


def observable_basis(c, observed, weights, predictability, repeatability, slopes):
    """Rows in slopes are action-sensitivity contrasts in standardized coordinates."""
    centered=observed-np.average(observed,axis=0,weights=weights)
    cov=(centered.T*weights)@centered/weights.sum()
    cov/=max(.01,np.trace(cov))
    slopes=np.atleast_2d(slopes)
    K=(1-c["geom"])*cov+np.diag(c["predict"]*np.square(predictability)+c["reliable"]*repeatability+.01)
    K+=c["sensitive"]*(slopes.T@slopes)/len(slopes)
    eig,evec=np.linalg.eigh(K)
    idx=np.argsort(eig)[-c["rank"]:]
    return evec[:,idx]*np.sqrt(np.maximum(eig[idx],.015))
