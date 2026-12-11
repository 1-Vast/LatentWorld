"""Verify and execute the user-supplied mathematical verification bundle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def run(bundle, output):
    with zipfile.ZipFile(bundle) as package:
        receipt = json.loads(package.read("provenance.json"))
        verified = {}
        for item in receipt["deliverables"]:
            name = item["name"]
            digest = sha256(package.read(name)).hexdigest()
            assert digest == item["sha256"], name
            verified[name] = digest
        report = bundle.with_name("LatentWorld_12_Questions_Research_2026-12-07.md")
        assert sha256(report.read_bytes()).hexdigest() == verified[report.name]
        expected = json.loads(package.read("math_checks.json"))
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace)
            script = path / "math_checks.py"
            script.write_bytes(package.read(script.name))
            check = path / "replay.json"
            subprocess.run([sys.executable, "-B", str(script), "--out", str(check)], check=True, cwd=path)
            actual = json.loads(check.read_bytes())
    assert actual == expected
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"bundle_sha256": sha256(bundle.read_bytes()).hexdigest(),
                                 "verified": verified, "matches_archived_json": True,
                                 "checks": actual}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    run(options.bundle, options.out)
