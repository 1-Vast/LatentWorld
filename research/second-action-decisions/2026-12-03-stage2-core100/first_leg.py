"""Fitted first-leg state passed into the calibrated Stage 2 readout."""
import numpy as np
import torch
from torch import nn
from src.world.path_batch import advance


class FirstLeg(nn.Module):
    def __init__(self, panel, features, params):
        super().__init__()
        self.panel, self.features = panel, tuple(features)
        for name, x in params.items():
            self.register_buffer(name, torch.as_tensor(x, dtype=torch.float64))

    @classmethod
    def fit(cls, f, data):
        if f.panel == "lung":
            names = tuple(data.genes[i] for i in f.encoder["ix"])
            return cls(f.panel, names, {key:f.encoder[key] for key in ("offset","center","basis","mu","delta","coef")})
        first = data.d["first"][f.tr]
        target = f.obs[f.tr]
        from operators import ridge_coef
        coef = ridge_coef(first-first.mean(0), target-target.mean(0), np.ones(len(first)), 1.)
        return cls(f.panel, (), dict(xm=first.mean(0), ym=target.mean(0), coef=coef))

    def start(self, state, *, baseline=None, features=()):
        if self.panel == "lung":
            if tuple(features) != self.features or baseline is None:
                raise ValueError("supply the training gene schema and measured pretreatment RNA")
            origin = (baseline.to(self.basis)+self.offset-self.center)@self.basis
        else:
            origin = self.ym.new_zeros(len(state["z"]), len(self.ym))
        return {**state, "response_origin":origin}

    def advance(self, experiment, state, batch, kind):
        action = batch["condition"]["features"]["first_protocol"]
        if not batch["condition"]["masks"]["first_protocol"].all():
            raise ValueError("missing first protocol")
        if "response_current" in state:
            raise ValueError("first-leg initializer called twice")
        if self.panel == "lung":
            if action.shape[1] != 1 or not (action == 1).all() or not batch["condition"]["active"].all():
                raise ValueError("lung first leg was fitted on one observed protocol")
            s = state["response_origin"]
            middle = s+self.delta+(s-self.mu)@self.coef
        else:
            a = torch.where(batch["condition"]["active"][:, None], action, 0)
            middle = (a.to(self.xm)-self.xm)@self.coef+self.ym
        next_state = advance(experiment, state, batch, kind)
        return {**next_state, "response_current":middle}
