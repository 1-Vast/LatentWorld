"""Emit fixed file paths and study-level roles for the two data tiers."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
catalog = root / "catalog"
manifest = json.loads((catalog / "candidate-static-assets.json").read_text())
roles = {"74cff64f-9da9-4b2a-9b3b-8a04a1598040": "val",
         "e51bae9a-c747-4b64-904a-4da7cda218ab": "test"}
records = []
for source in manifest["sources"]:
    uid = source["dataset_id"]
    tabula = uid == "53d208b0-2cfd-4366-9866-c3c6114081bc"
    path = (Path("/root/autodl-tmp/datatset/CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad")
            if tabula else root / "atlas" / f"{uid}.h5ad")
    records.append(dict(dataset_id=uid, collection_id=source["collection_id"], path=str(path),
                        split=roles.get(uid, "train"),
                        assays=[a for a in source["assays_catalog"] if a.startswith(("10x", "sci-RNA"))],
                        source_version="1c88f927-bcbb-4bb1-9881-281842945a2d" if tabula else manifest["build"],
                        bytes=45013733785 if tabula else source["lts_bytes"]))
for tier, specs in (("pilot", records[:1]), ("large", records)):
    (catalog / f"{tier}-sources.json").write_text(json.dumps(specs, indent=2) + "\n")
