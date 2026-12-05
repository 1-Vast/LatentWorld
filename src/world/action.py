"""Encode intervention descriptors and route the action and reference to the world model."""
from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence
from dataclasses import dataclass,asdict
import numpy as np
import torch
from torch import nn
from .blocks import MaskedVector,Block

@dataclass(frozen=True)
class ActionConfig:
    blocks: dict[str,int]
    dim: int=128
    heads: int=4
    depth: int=2
    def __post_init__(self):
        if self.dim<1 or self.heads<1 or self.dim%self.heads or self.depth<1: raise ValueError('action dimensions')
        if not self.blocks or any(not k.isidentifier() or type(v) is not int or v<1 for k,v in self.blocks.items()): raise ValueError('action blocks')
    def to_dict(self): return asdict(self)

class ActionEncoder(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c
        self.names=sorted(c.blocks); self.views=nn.ModuleDict({k:MaskedVector(c.blocks[k],c.dim) for k in self.names})
        self.types=nn.Parameter(torch.randn(len(self.names),c.dim)*.02)
        self.recorded=nn.Sequential(nn.Linear(2,c.dim),nn.SiLU(),nn.Linear(c.dim,c.dim))
        self.null=nn.Parameter(torch.zeros(1,1,c.dim))
        self.layers=nn.ModuleList([Block(c.dim,c.heads) for _ in range(c.depth)])
    def forward(self,features,masks,intensity,active):
        if intensity.ndim!=1 or active.shape!=intensity.shape or active.dtype!=torch.bool or not torch.isfinite(intensity).all() or (intensity<0).any(): raise ValueError('recorded intensity and active mask')
        b=len(intensity)
        if set(features)!=set(masks) or not set(features)<=set(self.names): raise ValueError('undeclared feature block')
        tokens=[]; present=[]
        for i,k in enumerate(self.names):
            f=features.get(k); m=masks.get(k)
            if f is not None and (m is None or f.shape!=(b,self.config.blocks[k]) or m.shape!=f.shape or m.dtype!=torch.bool): raise ValueError('action feature shape')
            p=m.any(-1)&active if m is not None else torch.zeros_like(active)
            if f is not None: m=m&active[:,None]
            v=self.views[k](f,m,(b,self.config.dim),intensity)
            tokens.append((v+self.types[i])*p[:,None]); present.append(p)
        observed=torch.stack(present,1)
        if (active&~observed.any(1)).any(): raise ValueError('active condition needs at least one observed descriptor block')
        q=self.null.expand(b,-1,-1)+self.recorded(torch.stack([intensity.masked_fill(~active,0).log1p(),active.to(intensity.dtype)],-1))[:,None]*active[:,None,None]
        h=torch.cat([q,torch.stack(tokens,1)],1); valid=torch.cat([torch.ones_like(active[:,None]),observed],1)
        for layer in self.layers: h=layer(h,valid)
        # Fixed token count; absent tokens are exactly zero. Pooling all valid tokens
        # into one action token ensures world never attends padding or missing blocks.
        return (h.masked_fill(~valid[...,None],0).sum(1)/valid.sum(1,keepdim=True))[:,None]


@dataclass(frozen=True, eq=False)
class ActionFeatures:
    """A recorded feature vector with its ordering, mask and declared provenance."""

    values: np.ndarray
    names: tuple[str, ...]
    known: np.ndarray
    provenance: str
    action_id: str

    def __post_init__(self):
        values = np.array(self.values, dtype=np.float64, copy=True)
        known = np.array(self.known, copy=True)
        names = tuple(self.names)
        if (values.ndim != 1 or not values.size or known.dtype != bool
                or known.shape != values.shape or len(names) != values.size):
            raise ValueError('action values, feature names and boolean mask must align')
        identities = (*names, self.provenance, self.action_id)
        if any(not isinstance(value, str) or not value.strip() for value in identities):
            raise ValueError('action needs nonempty feature names, provenance and identity')
        if len(set(names)) != len(names) or not np.isfinite(values[known]).all():
            raise ValueError('action needs unique feature names and finite known values')
        values.setflags(write=False)
        known.setflags(write=False)
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'known', known)
        object.__setattr__(self, 'names', names)

    def contrast(self, reference: 'ActionFeatures'):
        """Subtract a fully observed reference in the same declared feature coordinates."""
        if self.names != reference.names or self.provenance != reference.provenance:
            raise ValueError('action and reference feature coordinates differ')
        if not self.known.all() or not reference.known.all():
            raise ValueError('resolve unknown action features with a training-fitted policy first')
        with np.errstate(over='ignore'):
            delta = self.values - reference.values
        if not np.isfinite(delta).all():
            raise ValueError('action contrast must be finite')
        return delta


def reference_condition(condition):
    return {**condition, 'active': torch.zeros_like(condition['active']),
            'intensity': torch.zeros_like(condition['intensity'])}


class ConditionedExperiment(nn.Module):
    def __init__(self, world, action_config, source_kind='contemporaneous_control'):
        super().__init__()
        if action_config is not None and world.config.action_dim != action_config.dim:
            raise ValueError('action width mismatch')
        self.world = world
        self.action_encoder = ActionEncoder(action_config) if action_config is not None else None
        self.source_kind = source_kind

    def action(self, condition):
        if self.action_encoder is None:
            if condition['active'].any():
                raise ValueError('a natural-transition checkpoint has no trained drug action encoder')
            return condition['intensity'].new_zeros((len(condition['active']),1,self.world.config.action_dim))
        return self.action_encoder(**condition)

    def reference(self, condition):
        return self.action(reference_condition(condition))

    def forward(self, source, condition, **kwargs):
        return self.world(source, self.action(condition), null_action=self.reference(condition),
                          source_kind=self.source_kind, **kwargs)


def _active(record: Mapping) -> bool:
    value = record.get("active", True)
    if type(value) is not bool:
        raise ValueError("active must be a boolean; missing dose is not a vehicle label")
    return value


def _rdkit():
    try:
        from rdkit import Chem, DataStructs, rdBase
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise ImportError("chemical features require RDKit: pip install rdkit") from exc
    return Chem, DataStructs, rdBase, rdFingerprintGenerator, MurckoScaffold


def canonicalize_smiles(smiles: str, *, fragment_policy: str = "largest_organic") -> dict:
    """Return standardized identity and a conservative Murcko scaffold family.

    The largest organic fragment policy strips counterions but retains charge and
    stereochemistry; it does not merge enantiomers. The original SMILES is retained
    for auditing. All acyclic molecules share a conservative ``acyclic`` family
    because an empty Murcko scaffold is not a unique compound scaffold.
    """
    Chem, _, rdBase, _, MurckoScaffold = _rdkit()
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a nonempty string")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    if fragment_policy not in {"largest_organic", "preserve"}:
        raise ValueError("fragment_policy must be largest_organic or preserve")
    if fragment_policy == "largest_organic":
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        organic = [m for m in fragments if any(a.GetAtomicNum() == 6 for a in m.GetAtoms())]
        candidates = organic or list(fragments)
        mol = sorted(candidates, key=lambda m: (-m.GetNumHeavyAtoms(), Chem.MolToSmiles(m, isomericSmiles=True)))[0]
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold_smiles = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    compound_id = "smiles_sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
    family_id = ("murcko_sha256:" + hashlib.sha256(scaffold_smiles.encode()).hexdigest()
                 if scaffold_smiles else "murcko:acyclic")
    return {"original_smiles": smiles, "canonical_smiles": canonical,
            "compound_id": compound_id, "scaffold_smiles": scaffold_smiles,
            "family_id": family_id, "fragment_policy": fragment_policy,
            "rdkit_version": rdBase.rdkitVersion}


def target_features(records: Sequence[Mapping], vocabulary: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive lists mean known positives; unlisted targets remain unknown.

    Use ``known_absent_targets`` for evidence-backed negatives, or explicitly set
    ``target_coverage_complete=true`` only for a complete assayed target panel.
    Unknown targets never become measured zeros merely by not appearing in a list.
    """
    names = list(vocabulary)
    if not names or any(not isinstance(x, str) or not x for x in names) or len(names) != len(set(names)):
        raise ValueError("target vocabulary must contain unique nonempty identifiers")
    lookup = {x: i for i, x in enumerate(names)}
    x = np.zeros((len(records), len(names)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=bool)
    for i, record in enumerate(records):
        if not _active(record):
            continue
        if type(record.get("target_coverage_complete", False)) is not bool:
            raise ValueError("target_coverage_complete must be a boolean")
        positives = record.get("targets")
        negatives = record.get("known_absent_targets", [])
        if positives is None:
            if negatives or record.get("target_coverage_complete", False):
                raise ValueError("explicit targets=[] is required before declaring target coverage or negatives")
            continue
        if isinstance(positives, str) or isinstance(negatives, str):
            raise ValueError("targets and known_absent_targets must be lists, not strings")
        positives, negatives = set(positives), set(negatives)
        if positives & negatives:
            raise ValueError("a target cannot be both present and known absent")
        if any(not isinstance(t, str) or not t for t in positives | negatives):
            raise ValueError("target identifiers must be nonempty strings")
        if record.get("target_coverage_complete", False):
            mask[i] = True
        for target in positives:
            if target in lookup:
                x[i, lookup[target]] = 1.0
                mask[i, lookup[target]] = True
        for target in negatives:
            if target in lookup:
                mask[i, lookup[target]] = True
    return x, mask, np.asarray(names, dtype="U")


def featurize_compounds(records: Iterable[Mapping], *, n_bits: int = 2048,
                        radius: int = 2, target_vocabulary: Sequence[str] | None = None,
                        fragment_policy: str = "largest_organic") -> dict[str, np.ndarray]:
    """Build fixed schema action arrays plus audited compound/scaffold identities.

    Input: iterable of records with ``smiles`` and optional ``active``, ``targets``,
    ``known_absent_targets``, ``target_coverage_complete``. Inactive controls may
    omit SMILES. An active row may omit structure only if it has observed target
    evidence. Invalid supplied SMILES always raises; it never yields a zero vector.
    """
    records = list(records)
    if not records or type(n_bits) is not int or n_bits < 8 or type(radius) is not int or radius < 0:
        raise ValueError("nonempty records, n_bits>=8, radius>=0 are required")
    Chem, DataStructs, rdBase, rdFingerprintGenerator, _ = _rdkit()
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=True)
    features = np.zeros((len(records), n_bits), dtype=np.float32)
    masks = np.zeros_like(features, dtype=bool)
    identities = {k: [] for k in ("canonical_smiles", "compound_id", "scaffold_smiles", "family_id", "original_smiles")}
    for i, record in enumerate(records):
        smiles = record.get("smiles", record.get("canonical_smiles"))
        active = _active(record)
        if smiles is not None and smiles != "":
            metadata = canonicalize_smiles(smiles, fragment_policy=fragment_policy)
            if active:
                mol = Chem.MolFromSmiles(metadata["canonical_smiles"])
                array = np.zeros(n_bits, dtype=np.int8)
                DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), array)
                features[i] = array
                masks[i] = True
        elif active:
            metadata = {k: "" for k in identities}
        else:
            metadata = {k: "" for k in identities}
            metadata.update(compound_id="vehicle", family_id="vehicle")
        for key in identities:
            identities[key].append(metadata[key])
    output = {"action_structure_x": features, "action_structure_mask": masks,
              "action_structure_names": np.asarray([f"morgan_r{radius}_bit_{i}" for i in range(n_bits)], dtype="U"),
              "action_version": np.asarray(f"lcwm.chem.v1;rdkit={rdBase.rdkitVersion};morgan={radius},{n_bits};chirality=1;fragments={fragment_policy}"),
              **{k: np.asarray(v, dtype="U") for k, v in identities.items()}}
    present = masks.any(1)
    if target_vocabulary is not None:
        tx, tm, tn = target_features(records, target_vocabulary)
        output.update(action_targets_x=tx, action_targets_mask=tm, action_targets_names=tn)
        present |= tm.any(1)
    active = np.asarray([_active(r) for r in records], dtype=bool)
    if (active & ~present).any():
        raise ValueError("active compound has neither a valid structure nor observed target evidence")
    output["active"] = active
    return output
