"""Audit Expt10 feature identifiers and prepare the fixed eight-gene transfer panel."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def study_features(archive_path, genes, drugs):
    mappings, hashes = {}, {}
    wanted = set(genes)
    with ZipFile(archive_path) as archive:
        for drug in ("DMSO", *drugs):
            name = f"{drug}_expt10"
            with ZipFile(BytesIO(archive.read(f"{name}.zip"))) as sample:
                payload = sample.read(f"{name}/genes.tsv")
            hashes[name] = sha256(payload).hexdigest()
            mapping = {}
            for line in payload.decode("utf-8").splitlines():
                identifier, symbol = line.split("\t")
                if symbol in wanted:
                    if symbol in mapping or not re.fullmatch(r"ENSG[0-9]+", identifier):
                        raise ValueError(f"Ambiguous gene record {name}: {line}")
                    mapping[symbol] = identifier
            if mapping.keys() != wanted or len(set(mapping.values())) != len(wanted):
                raise ValueError(f"Non-unique panel mapping in {name}")
            mappings[name] = mapping
    reference = mappings["DMSO_expt10"]
    if any(mapping != reference for mapping in mappings.values()):
        raise ValueError("Expt10 gene identifiers differ across the nine samples")
    return reference, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "target", "cuomo", "jerber", "chemistry", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.target, allow_pickle=False) as archive:
        target = {name: archive[name] for name in ("source", "rna", "drug", "cell", "genes")}
    with np.load(args.cuomo, allow_pickle=False) as archive:
        cuomo_genes = archive["gene"]
    with np.load(args.jerber, allow_pickle=False) as archive:
        jerber_genes = archive["gene"]
        full = (archive["counts"] >= 10).all(1) & (archive["unit"] == "pool10")
        history = archive["mean"][full]
        times = archive["days"]
    assert len(set(cuomo_genes)) == len(cuomo_genes)
    assert len(set(jerber_genes)) == len(jerber_genes)
    assert len(set(target["genes"])) == len(target["genes"]) == 64
    assert np.isfinite(history).all()
    mapping, sample_hashes = study_features(args.archive, target["genes"], sorted(set(target["drug"])))
    intersections = {
        name: {key: mapping[key] for key in target["genes"] if mapping[key] in set(genes)}
        for name, genes in (("Cuomo", cuomo_genes), ("Jerber", jerber_genes))
    }
    shared = intersections["Jerber"]
    if len(shared) < 4:
        raise ValueError(f"Only {len(shared)} verified genes in the predeclared Jerber source")
    identifiers = np.array(list(shared.values()))
    source_cols = [np.flatnonzero(jerber_genes == identifier).item() for identifier in identifiers]
    target_cols = [np.flatnonzero(target["genes"] == symbol).item() for symbol in shared]
    chemistry = {row["drug"]: row["SMILES"] for row in json.loads(args.chemistry.read_text())}
    eligible = np.isin(target["drug"], list(chemistry))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    projection = np.random.default_rng(832).normal(size=(256, 8)) / np.sqrt(256)
    condition = {name: generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(chemistry[name])) @ projection
                 for name in sorted(set(target["drug"][eligible]))}
    package = args.out / "mixseq_transfer_panel.npz"
    np.savez_compressed(package, jerber=history[:, :, source_cols],
                        source=target["source"][eligible][:, target_cols],
                        rna=target["rna"][eligible][:, target_cols], drug=target["drug"][eligible],
                        cell=target["cell"][eligible], row=np.flatnonzero(eligible), gene=identifiers,
                        symbol=np.array(list(shared)), conditions=np.stack(
                            [condition[drug] for drug in target["drug"][eligible]]))
    receipt = {
        "sources_sha256": {name: digest(getattr(args, name)) for name in
                           ("archive", "target", "cuomo", "jerber", "chemistry")},
        "sample_feature_sha256": sample_hashes, "symbol_to_ensembl": mapping,
        "intersections": intersections, "rdkit": rdBase.rdkitVersion,
        "source_history_count": len(history), "source_days": times.tolist(),
        "source_component": "pool10", "target_row_count": int(eligible.sum()),
        "target_drugs": sorted(condition), "excluded_target_drugs": sorted(set(target["drug"][~eligible])),
        "package_sha256": digest(package), "preparation_code_sha256": digest(Path(__file__)),
    }
    (args.out / "mixseq_transfer_mapping.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in ("intersections", "source_history_count", "target_row_count")}))


if __name__ == "__main__":
    main()
