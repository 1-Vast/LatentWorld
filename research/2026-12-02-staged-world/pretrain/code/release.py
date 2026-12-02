"""Write the Stage 1A publication allowlist and SHA-256 receipts."""

import json

from acquire import ROOT, digest
from prepare import RESEARCH, SOURCE_PATHS


PANELS = ("sctie", "pbmc", "bmmc", "pbmc_transfer", "dynavelo_motif")


def record(path):
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest(path, "sha256")}


def main():
    data = ROOT / "data"
    evidence = ROOT / "evidence"
    ancillary = {"sources.json", "panels.json", "verification.json", "anchor-budget.json",
                 "aligned-shift.json", "aligned-shift-cuomo.npz", "aligned-shift-jerber.npz",
                 "motif-ranges.json"}
    panels = list(PANELS)
    records = [data / f"{name}.npz" for name in panels]
    docs = [ROOT / key for key in ("REPORT.md", "PROTOCOL.md", "FOLLOWUP.md")]
    code = sorted((ROOT / "code").glob("*.py"))
    files = sorted(p for p in evidence.iterdir()
                   if p.name in ancillary or any(p.name == f"{n}.json" or p.name.startswith(f"{n}-")
                                                 for n in panels))
    expected = [*docs, *code, *files, *records]
    assert all((evidence / f"{name}.json").exists() for name in panels)
    assert ancillary <= {p.name for p in files}
    report = {"panels": panels, "package_bytes": sum(p.stat().st_size for p in expected),
              "files": [record(p) for p in expected],
              "existing_release_dependencies": [
                  {"research_path": label, "bytes": (RESEARCH / label).stat().st_size,
                   "sha256": digest(RESEARCH / label, "sha256")} for label in sorted(SOURCE_PATHS.values())],
              "excluded": ["data/*.h5", "data/*.h5ad", "data/*.part", "data/slices-*", "data/orthology.tsv",
                           "code/__pycache__/"]}
    to = ROOT / "release-manifest.json"
    to.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(expected)} files, {report['package_bytes']} bytes")


if __name__ == "__main__":
    main()
