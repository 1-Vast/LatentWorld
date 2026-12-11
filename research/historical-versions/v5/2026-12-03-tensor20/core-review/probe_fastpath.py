"""Apply the research patch to a temporary overlay and check forward, backward and cleanup."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RESEARCH = HERE.parent / "scaling"
FIX = HERE / "fastpath-fixes.patch"


def probe(candidate, work):
    sys.path.insert(0, str(candidate))
    from src.drug import ActionConfig, ConditionedExperiment
    from src.world import LatentWorld, WorldConfig, path_batch
    from src.world.data import Archive, GeneStats
    from src.world.training import TrainConfig, read
    from src.world.trajectory import fit_transition, paths

    torch.manual_seed(144)
    torch.set_num_threads(1)
    fixture = runpy.run_path(str(ROOT / "tests/test_trajectory_evaluation.py"))
    fields = fixture["archive_data"]()
    for side in ("source", "target"):
        fields[side+"_observed"][:,7] = False
        odd = np.array([s.endswith("1") for s in fields["group_id"]])
        fields[side+"_observed"][odd,4] = False
        fields[side+"_valid"][::3,2:] = False
    fields["source_kind"] = np.array("contemporaneous_control")
    fields["source_time_hours"] = np.where(odd, np.nan, 12*fields["step_index"]).astype("f")
    data = work / "test.npz"
    np.savez(data, **fields)
    archive = Archive(data, "endpoint")
    stats = GeneStats.fit(archive)
    world = WorldConfig.small(8, width=16, heads=2, groups=4, latent=8, action_dim=4)
    model = ConditionedExperiment(LatentWorld(world), ActionConfig({"structure":1},dim=4),
                                  archive.source_kind).eval().requires_grad_(False)
    model.action_encoder.requires_grad_(True)
    model.world.transition.requires_grad_(True)
    cfg = TrainConfig(batch=2, cap=10, steps=1)
    chains = paths(archive, "train")
    chains = [chains[1], chains[0][1:], chains[2], chains[3][1:]]
    check = {}
    with tempfile.TemporaryDirectory(dir=work) as cache_folder:
        cache = path_batch.FrozenRows(cache_folder, model, archive, stats, cfg, "cpu",
                                      np.unique(np.concatenate(chains)))
        try:
            for magnitude in (0., 1e22):
                model.world.decoder.output[-1].bias.data[-1] = magnitude
                results = {}
                for mode in ("serial","group","fuse","cache"):
                    model.zero_grad(set_to_none=True)
                    loss = path_batch.path_objective(model, archive, chains, stats, cfg, "cpu",
                                                     np.random.default_rng(81), mode, cache)
                    loss.backward()
                    grads = {k:v.grad.detach().double().clone() for k,v in model.named_parameters()
                             if v.grad is not None}
                    if mode=="serial":
                        base, ref = loss.item(), grads
                    assert grads.keys()==ref.keys() and all(g.isfinite().all() for g in grads.values())
                    rel = (sum((g-ref[k]).square().sum().item() for k,g in grads.items()) /
                           sum(g.square().sum().item() for g in ref.values()))**.5
                    assert abs(loss.item()-base)<1e-5 and rel<1e-5
                    results[mode] = dict(loss=loss.item(), gradient_relative_l2=rel)
                check[str(magnitude)] = results
        finally:
            cache.close()
    assert not Path(cache_folder).exists()
    # Fail while live memmaps are referenced by the raising frame, and after cache construction.
    prod = ROOT / "research/2026-12-02-core-integration/production"
    tmp_cls = tempfile.TemporaryDirectory
    failures = {}
    for stage, attribute in (("construct","labels"),("train","path_objective")):
        locations = []
        def new_temp():
            directory = tmp_cls(dir=work)
            locations.append(Path(directory.name))
            return directory
        original = getattr(path_batch,attribute)
        sentinel = RuntimeError("injected fastpath " + stage)
        calls = 0
        def injected(*args,**kwargs):
            nonlocal calls
            calls += 1
            if stage=="train" or calls==2:
                assert list(locations[0].glob("*.npy"))
                raise sentinel
            return original(*args,**kwargs)
        with patch.object(tempfile,"TemporaryDirectory",new_temp), patch.object(path_batch,attribute,injected):
            try:
                fit_transition(prod/"inputs/edges.npz", prod/"artifacts/representation.pt",
                               work/"unused.pt", cfg, path_batching="cache")
            except RuntimeError as e:
                assert e is sentinel and len(locations)==1 and not locations[0].exists()
                failures[stage] = dict(same_exception=True, directory_removed=True, calls=calls)
            else:
                raise AssertionError("injected fault not raised")
    fits = {}
    for mode in ("serial","group","cache"):
        out = work/(mode+".pt")
        history = fit_transition(prod/"inputs/edges.npz",prod/"artifacts/representation.pt",out,
                                 replace(cfg,steps=2,batch=4,accumulation_steps=2,eval_every=2),
                                 path_batching=mode)
        state = read(out,"cpu")["world_state"]
        if mode=="serial":
            reference = state
            validation = history[-1]["validation"]
        gap = max((v.double()-reference[k].double()).abs().max().item()
                  for k,v in state.items() if v.numel())
        assert gap<1e-5 and abs(validation-history[-1]["validation"])<1e-5
        fits[mode] = dict(validation=history[-1]["validation"],max_weight_difference=gap)
    return dict(mixed_panels=check, cache_closed_on_success=True, injected_failures=failures,
                jerber_two_updates_accumulation_two=fits)


if __name__=="__main__":
    sys.path.insert(0,str(RESEARCH))
    from overlay import install
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        candidate = work/"candidate"
        install(ROOT,candidate)
        subprocess.run(["git","apply","--check",str(FIX)],cwd=candidate,check=True)
        subprocess.run(["git","apply",str(FIX)],cwd=candidate,check=True)
        result = probe(candidate,work)
    receipt = dict(system=platform.platform(),torch=str(torch.__version__),device="cpu",
                   patch_sha256=hashlib.sha256(FIX.read_bytes()).hexdigest(),
                   git_apply_check_and_apply=True, **result)
    (HERE/"fastpath-verification.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(json.dumps(receipt,indent=2))
