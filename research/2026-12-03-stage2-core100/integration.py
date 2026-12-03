"""Replay all outer predictions through actual Stage 2 schedule and world.step."""
import hashlib
import json
import pickle
from collections import defaultdict

import numpy as np
import torch
from first_leg import FirstLeg
from panels import Panels, score
from run100 import OUT, splitsets, write
from src.drug.action import ActionConfig
from src.drug.model import ConditionedExperiment
from src.world.config import WorldConfig
from src.world.model import LatentWorld
from stage2 import ResponseHead, compiled

torch.set_num_threads(1)
torch.manual_seed(293)


def batch(key, a, duration=None):
    x = torch.as_tensor(a, dtype=torch.float32)
    active = x.abs().sum(1)>0
    return {"source":{"elapsed_hours":None if duration is None else torch.full((len(x),), duration),
                      "event":active.long()}, "condition":{"features":{key:x}, "masks":{key:torch.ones_like(x, dtype=torch.bool)},
                      "active":active, "intensity":active.float()}}


def world(n, first, last):
    c = WorldConfig.small(64, groups=2, width=8, latent=4, heads=2, action_dim=8)
    return ConditionedExperiment(LatentWorld(c), ActionConfig(dict(first_protocol=first, protocol=last), dim=8, heads=2, depth=1)).eval()


@torch.no_grad()
def main():
    data = Panels()
    policies = json.loads((OUT/"gate_policy.json").read_text())
    raw = np.load(OUT/"predictions.npz")
    gated = np.load(OUT/"gated_predictions.npz")
    archive, rows = {}, []
    maxdiff = defaultdict(float)
    third_change, clockchecks, terminalchecks, checked = [], 0, 0, 0
    subdir = OUT/"stage2"
    subdir.mkdir(exist_ok=True)
    for (panel, fid, held), pol in zip(splitsets(data), policies):
        f = data.fold(panel, held)
        fit = pickle.loads((OUT/"weights"/f"{panel}_{fid}.pkl").read_bytes())["model"]
        selected = [q for q in f.groups if q[0] in held]
        indices = np.concatenate([q[2] for q in selected])
        gids = f.g[indices]
        n = len(gids)
        if panel == "lung":
            schema = [f"{drug} | {dose:g}" for drug, dose in data.actions]
            initial = data.x[gids][:, f.encoder["ix"]]
            init_native = initial[:, :64]
            first = np.ones((n, 1))
        else:
            schema = ["TgfB", "BMP", "Wnt", "RA", "Fgf", "Shh"]
            initial = None
            # The native plumbing has no measured pretreatment RNA in this panel.
            # Its neutral training reference never enters the scored RNA head.
            init_native = np.broadcast_to(f.encoder["center"], (n, 64)).copy()
            first = data.d["first"][gids]
        a = f.a[indices]
        experiment = world(n, first.shape[1], len(schema))
        native_x = torch.as_tensor(init_native, dtype=torch.float32)[:,None,:].repeat(1, 2, 1)
        valid = torch.ones((n, 2), dtype=torch.bool); valid[:, 1] = False
        start = experiment.world.initial_state(dict(x=native_x, valid=valid, observed=valid[:,:,None].expand_as(native_x), source_time_hours=torch.zeros(n)))
        leg = FirstLeg.fit(f, data)
        s0 = leg.start(start, baseline=None if initial is None else torch.tensor(initial), features=leg.features)
        s1 = leg.advance(experiment, s0, batch("first_protocol", first), "pretreatment")
        maxdiff["first_leg"] = max(maxdiff["first_leg"], float(abs(s1["response_current"].numpy()-f.z[gids]).max()))
        assert np.allclose(s1["response_current"].numpy(), f.z[gids])
        assert "source_time_hours" not in s1
        policy = (pol["base"], pol["rate"])
        for mode, strategy in (("open", None), ("gated", policy)):
            head = compiled(f, fit, schema, policy=strategy).eval()
            ckpt = subdir/f"{panel}_{fid}_{mode}.pt"
            torch.save(dict(head=head.state_dict(), first_leg=leg.state_dict(), panel=panel, feature_names=leg.features, action_names=schema,
                            output_genes=f.encoder["genes"].tolist() if panel=="iris" else [], train=f.tr.tolist()), ckpt)
            saved = torch.load(ckpt, map_location="cpu")
            restored = ResponseHead.restore(saved["head"])
            restored_leg = FirstLeg(saved["panel"], saved["feature_names"], saved["first_leg"])
            new_start = restored_leg.start(start, baseline=None if initial is None else torch.tensor(initial), features=leg.features)
            replay = restored_leg.advance(experiment, new_start, batch("first_protocol", first), "pretreatment")
            assert torch.equal(replay["response_current"], s1["response_current"])
            s2 = restored.advance(experiment, s1, batch("protocol", a), "pretreatment", schema=schema)
            assert torch.equal(valid, s2["valid"]) and not s2["z"][:, 1].count_nonzero()
            assert torch.equal(s2["response"], head(s1["response_origin"], s1["response_current"], torch.tensor(a)))
            yhat = s2["response"].numpy()
            shifts = 0
            for u, tag, ix, y in selected:
                key=f"{panel}_{fid}_{u}_{tag}"
                p = yhat[shifts:shifts+len(ix)]
                base = raw[key+"_open"] if mode=="open" else gated[key+"_gated"]
                shifted = p-base
                err = float(np.max(abs(shifted-shifted[:1])))
                maxdiff["branch_delta"] = max(maxdiff["branch_delta"], err)
                assert err < 1e-7
                archive[key+"_"+mode] = p
                rows.append(dict(panel=panel, unit=int(u), mode=mode, **score(panel, y, p)))
                checked += 1
                shifts += len(ix)
            if panel == "iris":
                next_batch = batch("protocol", np.roll(a, 1, axis=0))
                s3 = restored.advance(experiment, s2, next_batch, "pretreatment", schema=schema)
                manual = restored(s2["response_origin"], (s2["response"]-restored.rna_center)@restored.basis,
                                  next_batch["condition"]["features"]["protocol"])
                assert torch.allclose(manual, s3["response"])
                altered = {**s2, "response_current":s2["response_current"].roll(1,0)}
                alternative = restored.advance(experiment, altered, next_batch, "pretreatment", schema=schema)
                third_change.append(dict(mode=mode, fold=fid, effect=float((s3["response"]-alternative["response"]).abs().max())))
            else:
                try:
                    restored.advance(experiment, s2, batch("protocol", a), "pretreatment", schema=schema)
                except ValueError as exc:
                    assert "molecular state" in str(exc)
                    terminalchecks += 1
                else:
                    raise AssertionError("functional readout was recycled as a cell state")
            if fid == 0:
                timed = leg.advance(experiment, s0, batch("first_protocol", first, 3.), "pretreatment")
                timed = restored.advance(experiment, timed, batch("protocol", a, 4.), "pretreatment", schema=schema)
                assert torch.all(timed["source_time_hours"]==7)
                try:
                    restored.advance(experiment, s1, batch("protocol", a), "pretreatment", schema=schema[::-1])
                except ValueError as exc:
                    assert "schema" in str(exc)
                    clockchecks += 1
                else:
                    raise AssertionError("schema mismatch was silently accepted")
    np.savez_compressed(OUT/"calibrated_predictions.npz", **archive)
    out = {}
    for panel in ("iris", "lung"):
        out[panel] = {}
        for mode in ("open", "gated"):
            rr=[r for r in rows if r["panel"]==panel and r["mode"]==mode]
            out[panel][mode] = {k:float(np.mean([np.mean([r[k] for r in rr if r["unit"]==u]) for u in sorted(set(r["unit"] for r in rr))]))
                                 for k in rr[0] if k not in ("panel","unit","mode")}
    assert max(v["effect"] for v in third_change)>1e-8 and checked>0
    import src.world.path_batch as path_batch
    from pathlib import Path
    source_hash = hashlib.sha256(Path(path_batch.__file__).read_bytes()).hexdigest()
    write("integration.json", dict(metrics=out, comparisons=checked, errors=dict(maxdiff), third_step=third_change,
                                  terminal_checks=terminalchecks, schema_and_clock_checks=clockchecks, path_batch_sha256=source_hash))
    print(out, dict(maxdiff), checked)


if __name__=="__main__":
    main()
