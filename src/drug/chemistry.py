"""Offline chemical action features with explicit missing-knowledge masks.

RDKit is optional until a chemical structure is requested. No response signatures,
network lookups, learned drug IDs, or target imputation are used here.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence
import numpy as np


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
