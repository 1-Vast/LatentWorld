"""Catch accidental optimization of action weights on natural (null-action) histories."""
import numpy as np
import torch

from src.world.config import WorldConfig
from src.world.training import TrainConfig, fit_endpoint, pretrain, read
from src.world.trajectory import fit_transition
from validation.synthetic import make


def test_natural_pretraining_and_partial_protocol_freeze(tmp_path):
    make(tmp_path)
    with np.load(tmp_path / "endpoint.npz") as f:
        drug = dict(f)
    roles = ("train", "val", "test")
    rows = np.concatenate([np.flatnonzero(drug["split"] == role)[:2] for role in roles])
    edges = {k: v[rows].copy() if v.ndim and len(v) == len(drug["split"]) else v
             for k, v in drug.items()}
    chains = np.repeat(["natural/" + r for r in roles], 2)
    edges.update(source_kind=np.array("pretreatment"), group_id=chains, trajectory_id=chains,
                 step_index=np.tile([0, 1], 3), event=np.zeros(6, int), elapsed_hours=np.full(6, 12.),
                 condition_id=np.full(6, "natural"), background_id=np.full(6, "abstract"),
                 active=np.zeros(6, bool), intensity=np.zeros(6, "f"),
                 source_id=np.char.add(chains, np.tile(["/0", "/1"], 3)),
                 target_id=np.char.add(chains, np.tile(["/1", "/2"], 3)))
    edges["source_x"][1::2] = edges["target_x"][::2, :edges["source_x"].shape[1]]
    np.savez(tmp_path / "edges.npz", **edges)
    cfg = TrainConfig(steps=2, eval_every=2, batch=2, cap=24, flow_steps=2, lr=.001)
    world = WorldConfig.small(24, width=16, heads=2, groups=4, latent=8, action_dim=8, context_dim=2)
    pretrain(tmp_path / "static.npz", tmp_path / "source.pt", cfg, world_config=world)
    fit_transition(tmp_path / "edges.npz", tmp_path / "source.pt", tmp_path / "base.pt", cfg)
    base = read(tmp_path / "base.pt")
    initial = read(tmp_path / "source.pt")["world_state"]
    changed = {k for k,v in base["world_state"].items() if not torch.equal(v, initial[k])}
    assert changed == {"transition." + k for k in base["base_initial_state"]}
    assert all(k.startswith("transition.drift_") or k == "transition.protocol_weights" for k in changed)
    clock = base["world_state"]["transition.protocol_weights"]
    assert clock[:2].count_nonzero() and not clock[2:].count_nonzero()

    n = len(drug["active"])
    drug.update(event=np.ones(n, int), elapsed_hours=np.full(n, 24.))
    np.savez(tmp_path / "drug.npz", **drug)
    fit_endpoint(tmp_path / "drug.npz", tmp_path / "base.pt", tmp_path / "fixed.pt", cfg, transfer="freeze")
    fixed = read(tmp_path / "fixed.pt")["world_state"]
    for k in changed - {"transition.protocol_weights"}:
        assert torch.equal(fixed[k], base["world_state"][k])
    assert torch.equal(fixed["transition.protocol_weights"][:2], clock[:2])
    assert fixed["transition.protocol_weights"][2].count_nonzero()
