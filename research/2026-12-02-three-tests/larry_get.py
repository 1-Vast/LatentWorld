"""Acquire the published clone-split RNA measurements with resumable, checked ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import requests

ROOT=Path(__file__).resolve().parent
BASE="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4185nnn/GSM4185644/suppl/GSM4185644_stateFate_cytokinePerturbation_"
SIZES={"metadata.txt.gz":1841487,"clone_matrix.mtx.gz":107044,"gene_names.txt.gz":66143,"normed_counts.mtx.gz":341833106}


def main():
    root=ROOT/"larry-source"
    root.mkdir(exist_ok=True)
    records={}
    for name,size in SIZES.items():
        path=root/name
        if not path.exists() or path.stat().st_size!=size:
            chunk=8*1024*1024
            ranges=[(i,min(i+chunk,size)-1) for i in range(0,size,chunk)]
            def download(span):
                i,j=span
                part=root/f"{name}.{i}.part"
                if part.exists() and part.stat().st_size==j-i+1:
                    return part
                for attempt in range(4):
                    try:
                        with requests.get(BASE+name+f"?piece={i}",headers={"Range":f"bytes={i}-{j}"},
                                          stream=True,timeout=(15,45)) as response:
                            response.raise_for_status()
                            if response.status_code!=206 and len(ranges)>1:
                                raise RuntimeError("partial transfer not honored")
                            if response.status_code==206:
                                assert response.headers["Content-Range"]==f"bytes {i}-{j}/{size}"
                            with part.open("wb") as stream:
                                for block in response.iter_content(262144):
                                    stream.write(block)
                        assert part.stat().st_size==j-i+1
                        return part
                    except (requests.RequestException,RuntimeError,AssertionError):
                        if attempt==3:raise
                        time.sleep(1+attempt)
            with ThreadPoolExecutor(6) as pool:
                parts=list(pool.map(download,ranges))
            with path.open("wb") as stream:
                for part in parts:stream.write(part.read_bytes())
            assert path.stat().st_size==size
            for part in parts:part.unlink()
        with path.open("rb") as stream:
            hasher=hashlib.sha256()
            for block in iter(lambda:stream.read(1024*1024),b""):hasher.update(block)
            sha=hasher.hexdigest()
        records[name]=dict(url=BASE+name,bytes=size,sha256=sha)
        print(name,size,flush=True)
    (ROOT/"larry-source.json").write_text(json.dumps(records,indent=2))


if __name__=="__main__":
    main()
