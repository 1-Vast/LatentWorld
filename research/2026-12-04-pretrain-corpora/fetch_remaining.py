"""Download the approved Census releases other than the reused atlas, three at a time."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
sources = json.loads((base / "catalog/candidate-static-assets.json").read_text())["sources"]
tabula = "53d208b0-2cfd-4366-9866-c3c6114081bc"
sea = "6f7fd0f1-a2ed-4ff1-80d3-33dde731cbc3"


def run(row):
    uid = row["dataset_id"]
    with (base / f"logs/{uid}.log").open("a") as out:
        rc = subprocess.run([sys.executable, "-u", str(base / "scripts/fetch_census.py"),
                             str(base / "atlas"), uid, str(row["lts_bytes"]),
                             "--workers", "14"], stdout=out, stderr=subprocess.STDOUT).returncode
    return uid, rc


if __name__ == "__main__":
    others = sorted((row for row in sources if row["dataset_id"] not in (tabula, sea)),
                    key=lambda row: row["lts_bytes"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(run, row) for row in others]
        failed = False
        for future in as_completed(tasks):
            uid, rc = future.result()
            print(uid, rc, flush=True)
            failed |= bool(rc)
    sys.exit(int(failed))
