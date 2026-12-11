"""Research adapter for calibrated action contrasts and reusable population RNA."""
import torch
from torch import nn
from src.world.path_batch import advance


class ResponseHead(nn.Module):
    def __init__(self, fit, reference_actions, weights, reference_endpoint, schema, *, shared=False, projection=None, policy=None):
        super().__init__()
        self.schema = tuple(schema)
        self.shared = shared
        self.policy = policy
        self.kinds = tuple(k for k, _ in fit.blocks)
        self.factor = fit.factor
        def buffer(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float64))
        buffer("base", fit.base)
        buffer("center", fit.center)
        buffer("scale", fit.scale)
        buffer("ref", reference_actions)
        buffer("weights", weights)
        buffer("endpoint", reference_endpoint)
        if fit.mono is not None:
            buffer("mono", fit.mono)
        if projection is not None:
            buffer("rna_center", projection["center"])
            buffer("basis", projection["basis"])
        for k, (_, coef) in enumerate(fit.blocks):
            buffer("coef_"+str(k), coef)

    def raw(self, s, z, a, shared):
        q = (torch.cat((s, z, z-s), -1)-self.center)/self.scale
        width = z.shape[-1]
        value = self.base[0]+a@self.base[1:]
        for idx, kind in enumerate(self.kinds):
            if shared and kind not in ("common", "mono"):
                continue
            action = a
            if kind in ("mono", "mono_state"):
                if hasattr(self, "mono"):
                    action = a@self.mono
                else:
                    i, j = torch.triu_indices(a.shape[-1], a.shape[-1], 1, device=a.device)
                    action = torch.cat((a, a[:, i]*a[:, j]), -1)
            if kind in ("common", "mono"):
                feature = action
            else:
                if kind == "direct_state":
                    state = q[:, :width]
                elif kind == "origin_mid":
                    state = q[:, :2*width]
                elif kind in ("change", "supported"):
                    state = q[:, 2*width:]
                else:
                    state = q[:, width:2*width]
                if kind in ("bounded", "mono_state"):
                    state = torch.tanh(state)
                if kind == "supported":
                    state = state/(state.norm(dim=-1, keepdim=True)/width**.5).clamp_min(1)
                feature = (state.unsqueeze(2)*action.unsqueeze(1)).flatten(1)
            value = value+feature@getattr(self, "coef_"+str(idx))
        return self.factor*value

    def potential(self, s, z, a):
        if self.policy is None:
            return self.raw(s, z, a, self.shared)
        base, rate = self.policy
        common = self.raw(s, z, a, True) if base else self.base[0]+a@self.base[1:]
        if not rate:
            return common
        z_ref = s+self.center[-s.shape[1]:]
        return common+rate*(self.raw(s, z, a, False)-self.raw(s, z_ref, a, False))

    def forward(self, s, z, a):
        # Subtract the same training-menu centroid from every candidate at a given state.
        s, z, a = (x.to(self.base) for x in (s, z, a))
        n = len(self.ref)
        ref = self.ref.repeat(len(z), 1)
        values = self.potential(s.repeat_interleave(n, 0), z.repeat_interleave(n, 0), ref)
        centroid = (values.reshape(len(z), n, -1)*self.weights[None, :, None]).sum(1)
        return self.endpoint+self.potential(s, z, a)-centroid

    def advance(self, experiment, state, batch, kind, *, schema):
        if tuple(schema) != self.schema:
            raise ValueError("action schema mismatch")
        cond = batch["condition"]
        action, mask = cond["features"]["protocol"], cond["masks"]["protocol"]
        if not mask[cond["active"]].all() or action.shape[-1] != len(self.schema):
            raise ValueError("active actions require complete named protocol coordinates")
        if "response_current" not in state:
            raise ValueError("this step needs a predicted or observed molecular state")
        native = advance(experiment, state, batch, kind)
        a = torch.where(cond["active"][:, None], action, 0)
        if not ((a == 0) | (a == 1)).all() or (hasattr(self, "mono") and not (a.sum(1) == 1).all()):
            raise ValueError("request an intervention covered by the panel encoding")
        y = self(state["response_origin"], state["response_current"], a)
        native["response"] = y
        if hasattr(self, "basis"):
            native["response_current"] = (y-self.rna_center)@self.basis
        else:
            # A functional assay alone supplies no next molecular state.
            native.pop("response_current")
        return native

    def get_extra_state(self):
        return dict(schema=self.schema, kinds=self.kinds, factor=self.factor, shared=self.shared, policy=self.policy)

    def set_extra_state(self, state):
        if tuple(state["schema"]) != self.schema or tuple(state["kinds"]) != self.kinds:
            raise ValueError("checkpoint schema or fitted block order differs")
        self.factor, self.shared = state["factor"], state["shared"]
        self.policy = state["policy"]

    @classmethod
    def restore(cls, state):
        from types import SimpleNamespace
        meta = state["_extra_state"]
        blocks = [(kind, state["coef_"+str(i)]) for i, kind in enumerate(meta["kinds"])]
        fit = SimpleNamespace(blocks=blocks, factor=meta["factor"], mono=state.get("mono"),
                              base=state["base"], center=state["center"], scale=state["scale"])
        projection = {"center":state["rna_center"], "basis":state["basis"]} if "basis" in state else None
        obj = cls(fit, state["ref"], state["weights"], state["endpoint"], meta["schema"], shared=meta["shared"],
                  projection=projection, policy=meta["policy"])
        obj.load_state_dict(state)
        return obj


def compiled(f, model, schema, *, shared=False, policy=None):
    import numpy as np
    # Equal weight per training source and per observed endpoint within it.
    acts, anchors, w = [], [], []
    for u in f.tr:
        idx = np.where(f.g == u)[0] if f.panel == "lung" else f.train_rows[u]
        acts.extend(f.a[idx])
        anchors.extend(f.b[idx])
        w.extend([1./(len(f.tr)*len(idx))]*len(idx))
    unique, index = np.unique(np.array(acts), axis=0, return_inverse=True)
    mass = np.bincount(index, weights=w)
    center = np.average(anchors, axis=0, weights=w)
    return ResponseHead(model, unique, mass, center, schema, shared=shared, policy=policy, projection=f.encoder if f.panel == "iris" else None)
