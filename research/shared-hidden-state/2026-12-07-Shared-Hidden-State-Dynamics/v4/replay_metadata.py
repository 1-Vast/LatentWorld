"""Replay the frozen metadata audit with an explicit dataset path."""

import argparse
import csv
import json
import runpy
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sciplex", type=Path, help="Path to the original sci-Plex3 H5AD")
    parser.add_argument("output", type=Path, help="New directory for the replay results")
    args = parser.parse_args()
    if not args.sciplex.is_file():
        parser.error(f"sci-Plex3 H5AD not found: {args.sciplex}")

    audit_path = Path(__file__).with_name("audit_metadata.py")
    audit = runpy.run_path(str(audit_path))["main"]
    runtime = audit.__globals__
    open_h5ad = runtime["h5py"].File

    def open_sciplex(_recorded_path, mode):
        return open_h5ad(args.sciplex, mode)

    def write_table(name, columns, rows):
        with (args.output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, delimiter="\t", lineterminator="\n", restval="NA")
            writer.writeheader()
            writer.writerows(rows)

    def write_json(name, data):
        (args.output / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    args.output.mkdir(parents=True)
    # Keep the historical paths written as evidence, and redirect only file access.
    runtime["h5py"] = SimpleNamespace(File=open_sciplex)
    runtime["write_tsv"] = write_table
    runtime["write_json"] = write_json
    audit()


if __name__ == "__main__":
    main()
