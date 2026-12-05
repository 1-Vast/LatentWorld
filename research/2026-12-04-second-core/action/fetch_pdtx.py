"""Retrieve only the nine pinned public files used in the TNBC data audit."""
from pathlib import Path
from urllib.parse import quote,unquote
from urllib.request import Request,urlopen
import hashlib
import json
import shutil

OWNER = "cclab-brca/Dynamics_TNBC_clinical_trial"
REV = "943d65ecbb92216cd2d78601f3b2aa2db0ba69fe"
ROOT = Path(__file__).resolve().parent


def open_url(url):
    return urlopen(Request(url, headers={"User-Agent":"LatentWorld-source-verification"}),timeout=120)


if __name__ == "__main__":
    with open_url(f"https://api.github.com/repos/{OWNER}/git/trees/{REV}?recursive=1") as res:
        tree = json.load(res)
    assert tree["sha"] == REV and not tree["truncated"]
    for line in (ROOT/"raw-sha256.txt").read_text().splitlines():
        digest,target = line.split(maxsplit=1)
        path = ROOT/target
        path.parent.mkdir(exist_ok=True)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:
            continue
        filename = unquote(path.name)
        found = [x["path"] for x in tree["tree"] if Path(x["path"]).name == filename]
        assert len(found)==1, (filename,found)
        tmp = path.with_name(path.name+".partial")
        with open_url(f"https://raw.githubusercontent.com/{OWNER}/{REV}/"+quote(found[0])) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src,out)
        assert hashlib.sha256(tmp.read_bytes()).hexdigest()==digest,filename
        tmp.replace(path)
