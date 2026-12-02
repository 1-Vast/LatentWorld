"""Fetch frozen public schedule tables and independent fluorescence records on the server."""
import base64
import hashlib
import json
from pathlib import Path
import zipfile
import requests

ROOT=Path(__file__).resolve().parent
BASE="https://api.github.com/repos/yakavetsiv/ml-mf_chemo"


def get(u):
    r=requests.get(u,timeout=(12,45));r.raise_for_status();return r


def main():
    out=ROOT/"inputs";out.mkdir(exist_ok=True)
    head="e38fc0ded24abbf5bc8a87cf6d05f320ed01565c"
    tree=get(BASE+"/git/trees/"+head+"?recursive=1").json()["tree"]
    src={}
    for name,tag in (("FAC/sequential/data/data_FAC_seq.csv","fac"),("OLA-IBET/sequential/data/data_OLA-IBET_seq.csv","pdo")):
        row=next(i for i in tree if i["path"]==name)
        b=base64.b64decode(get(row["url"]).json()["content"])
        assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==row["sha"]
        (out/(tag+".csv")).write_bytes(b);src[tag]=dict(commit=head,url=row["url"],sha256=hashlib.sha256(b).hexdigest())
    url="https://datadryad.org/downloads/file_stream/4089491"
    listing=get("https://datadryad.org/api/v2/versions/367012/files").json()["_embedded"]["stash:files"]
    meta=next(v for v in listing if v["path"]=="data.zip")
    if not (out/"dryad.zip").exists():
        try:
            response=get(url)
        except requests.HTTPError as exc:
            src["dryad"]=dict(url=url,version=367012,status=exc.response.status_code,used=False)
            (ROOT/"source-receipt.json").write_text(json.dumps(src,indent=2))
            return
        (out/"dryad.zip").write_bytes(response.content)
    b=(out/"dryad.zip").read_bytes()
    assert len(b)==meta["size"] and hashlib.sha256(b).hexdigest()==meta["digest"]
    with zipfile.ZipFile(out/"dryad.zip") as z:
        assert z.testzip() is None
        print(z.namelist())
    src["dryad"]=dict(url=url,sha256=meta["digest"],version=367012,bytes=len(b))
    (ROOT/"source-receipt.json").write_text(json.dumps(src,indent=2))


if __name__=="__main__":main()
