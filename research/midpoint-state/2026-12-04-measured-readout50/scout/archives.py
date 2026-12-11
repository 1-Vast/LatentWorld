"""Locate and copy the published melanoma and patient-model functional data workbooks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib
import json
import re
import requests


SOURCE = "NIHMS1968154-supplement-Source_Data.xlsx"
CRYSTAL = "NIHMS659400-supplement-Database.xlsx"


def fetch(args):
    paper, url = args
    root = Path("raw") / (paper + ".1")
    root.mkdir(exist_ok=True, parents=True)
    try:
        response = requests.get(url, timeout=(8,35), verify=True)
        b = response.content
        print(response.status_code, len(b), url, flush=True)
        if not b.startswith(b"PK"):
            print(re.findall(r'[^\s<>"\']*(?:xlsx|supplementaryFiles)[^\s<>"\']*', b.decode(errors="ignore"))[:10], flush=True)
            return
        z = ZipFile(BytesIO(b))
        if "xl/workbook.xml" in z.namelist():
            target = root / (url.split("/")[-1] if url.split("/")[-1].endswith(".xlsx") else SOURCE)
            target.write_bytes(b)
            _record(target,url)
        else:
            print("zip", z.namelist()[:20], flush=True)
            for n in z.namelist():
                if n.endswith(".xlsx"):
                    path=root / Path(n).name
                    path.write_bytes(z.read(n))
                    _record(path,url)
    except Exception as e:
        print(type(e).__name__, url, str(e)[:110], flush=True)


def _record(path,url):
    path.with_suffix(path.suffix+".origin.json").write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)))


if __name__ == "__main__":
    urls = []
    for pmc,file in [('PMC10918730',SOURCE),('PMC4388482',CRYSTAL)]:
        suffix=pmc[-3:]
        urls.extend((pmc, u) for u in [
            f'https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/bin/{file}',
            f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/supplementaryFiles',
            f'https://www.ebi.ac.uk/biostudies/files/S-E{pmc}/{file}',
            f'http://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/{suffix}/S-E{pmc}/Files/{file}',
            f'https://europepmc.org/articles/{pmc}/bin/{file}',
        ])
    urls.extend(('PMC10918730', f'https://static-content.springer-cdn.net/esm/art%3A10.1038%2Fs41559-023-02255-x/MediaObjects/41559_2023_2255_MOESM{i}_ESM.xlsx') for i in range(1,6))
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch,urls))
