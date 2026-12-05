"""Fetch only five published BT474 count tables and their treatment-time metadata."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
COMMIT = "d854c6524c0a65d705924bc2f9ff69e1c3fee1b8"
BASE = f"https://raw.githubusercontent.com/brocklab/Drug-Response-Dynamics-Model-Calibration/{COMMIT}/"


def fetch(path):
    name = path.rsplit("/",1)[1]
    dest = HERE/"source"/name
    if not dest.exists():
        response = requests.get(BASE+path,timeout=45)
        response.raise_for_status()
        dest.write_bytes(response.content)
    return {"path":path,"bytes":dest.stat().st_size,"sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}


if __name__=="__main__":
    (HERE/"source").mkdir(exist_ok=True)
    files = [f"BT474-{folder}/GH1950_{n}treat_{suffix}.xlsx" for n in range(1,6)
             for folder,suffix in [("Cell-Count-Data","working_mod_8_22"),("Conditions-Data","conditions")]]
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(fetch,files))
    (HERE/"sources.json").write_text(json.dumps({"commit":COMMIT,"files":records},indent=2)+"\n",encoding="utf8")
