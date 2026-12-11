"""Stream public study bytes to the experiment server. Local disk holds no count matrices."""
import argparse
import concurrent.futures
import getpass
import io
import json
import os
from pathlib import PurePosixPath
import re
import struct
import time
import zipfile
import zlib

import paramiko
import requests


SIZE = 1706772751
FILE_ID = 44157638


def fetch(file_id, byte_range=None):
    url = f"https://ndownloader.figshare.com/files/{file_id}"
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    for trial in range(5):
        try:
            response = requests.get(url, params={"download": 1, "rnd": time.time_ns()},
                                    headers=headers, timeout=(9, 95))
            response.raise_for_status()
            if byte_range:
                assert response.status_code == 206
                assert len(response.content) == byte_range[1] - byte_range[0] + 1
            return response.content
        except (requests.RequestException, AssertionError):
            if trial == 4:
                raise RuntimeError(f"range transfer failed for file {file_id}")


def stream(client, remote, name, data):
    with client.open_sftp() as sftp:
        temp=remote + "/" + name + f".{os.getpid()}.part"
        with sftp.open(temp, "wb") as out:
            out.set_pipelined(True)
            out.write(data)
        sftp.posix_rename(temp,remote + "/" + name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--tail", type=int, default=0, help="Resume the last N files in reverse order")
    args = parser.parse_args()
    remote = args.directory
    assert remote.startswith("/root/autodl-tmp/lcw_barcode_flow.")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.connect("connect.westb.seetacloud.com", port=31447, username="root",
                   password=getpass.getpass("SSH password: "), look_for_keys=False, allow_agent=False)
    tail = fetch(FILE_ID, (SIZE-65574, SIZE-1))
    index = zipfile.ZipFile(io.BytesIO(tail))
    complete = []
    for item in index.infolist():
        name = PurePosixPath(item.filename).name
        if "__MACOSX" in item.filename or "_gDNA" not in name or not name.endswith(".txt"):
            continue
        match = re.search(r"AJF009_(.+?)_gDNA", name)
        group = re.sub(r"_\d+$", "", match[1]).replace("FirstSample1", "FirstSample")
        complete.append(dict(name=name, group=group, offset=item.header_offset+SIZE-len(tail),
                             compressed=item.compress_size, size=item.file_size, crc=item.CRC))
    get_group = lambda k: [v for v in complete if v["group"] == k]
    # One predeclared technical file per biological condition. Multiple lanes do not count
    # as independent cultures. Process all other lanes if requested, keeping primary selection.
    main_files = [min(get_group(k), key=lambda i: ("run3" in i["name"],len(i["name"]),i["name"]))
                  for k in sorted({v["group"] for v in complete})]
    manifest = {"dataset":25024466,"zip":FILE_ID,"entries":complete,"primary":main_files}
    stream(client,remote,"source-index.json",json.dumps(manifest,indent=2).encode())
    print("technical files, biological labels, compressed primary bytes",len(complete),len(main_files),
          sum(i["compressed"] for i in main_files), flush=True)

    def one(v):
        name = v["name"] + ".member"
        with client.open_sftp() as sftp:
            try:
                if sftp.stat(remote+"/"+name).st_size >= v["compressed"]:
                    return name
            except FileNotFoundError:
                pass
            if args.all:
                try:
                    if sftp.stat(remote+"/"+v["name"]+".column.z").st_size>0:
                        return v["name"]+".column.z"
                except FileNotFoundError:
                    pass
        # ZIP stores the local header with variable filename/extra lengths. Request a small margin.
        start = v["offset"]
        data = fetch(FILE_ID,(start,min(SIZE-1,start+v["compressed"]+640)))
        assert data[:4] == b"PK\x03\x04"
        fn,extra = struct.unpack_from("<HH",data,26)
        assert PurePosixPath(data[30:30+fn].decode()).name == v["name"]
        end = 30+fn+extra+v["compressed"]
        if args.all:
            # Lossless transport: every author member has the same barcode prefix column.
            # The receiving server checks the reconstructed original bytes against its ZIP CRC.
            raw=zlib.decompress(data[30+fn+extra:end],-15)
            assert len(raw)==v["size"] and zlib.crc32(raw)==v["crc"]
            col=re.sub(rb"(?m)^[^\t\r\n]+\t",b"",raw)
            stream(client,remote,v["name"]+".column.z",zlib.compress(col))
        else:
            stream(client,remote,name,data[:end])
        return name

    # The author's human-readable IDs allow the six experimental spike-ins to be removed consistently.
    with client.open_sftp() as sftp:
        try:
            have_ref = sftp.stat(remote+"/FeatureReference_filtered.csv").st_size == 35885219
        except FileNotFoundError:
            have_ref = False
    if not have_ref:
        feature = fetch(44157530)
        assert len(feature) == 35885219
        stream(client,remote,"FeatureReference_filtered.csv",feature)
    todo=complete if args.all else main_files
    if args.tail:
        todo=list(reversed(todo[-args.tail:]))
    for result in concurrent.futures.ThreadPoolExecutor(5).map(one,todo):
        print(result, flush=True)
    client.close()


if __name__ == "__main__":
    main()
