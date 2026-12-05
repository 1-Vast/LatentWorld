"""Inspect the public source archives on the research server using range GETs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import requests


class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.http = requests.Session()
        response = self.http.get(url, headers={'Range': 'bytes=0-0'}, timeout=40)
        response.raise_for_status()
        self.size = int(response.headers['Content-Range'].split('/')[-1])
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = max(0, [0, self.position, self.size][whence] + offset)
        return self.position

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.position + n)
        if end <= self.position:
            return b''
        start = self.position
        if end - start <= 65536:
            data = self.range(start, end)
        else:
            with ThreadPoolExecutor(max_workers=12) as pool:
                chunks = [pool.submit(self.range, i, min(i + 65536, end))
                          for i in range(start, end, 65536)]
                data = b''.join(future.result() for future in chunks)
        self.position = end
        return data

    def range(self, start, end):
        bounds = f'bytes={start}-{end - 1}'
        url = self.url.replace('pmc-oa-opendata.s3.amazonaws.com/', 's3.amazonaws.com/pmc-oa-opendata/')
        cache = Path('range-cache') / self.url.rsplit('/', 1)[1] / f'{start}-{end}'
        cache.parent.mkdir(exist_ok=True, parents=True)
        if cache.exists() and cache.stat().st_size == end - start:
            return cache.read_bytes()
        for _ in range(4):
            downloaded = subprocess.run(['curl', '--fail', '--silent', '--show-error',
                                         '--max-time', '40', '--header', 'Range: ' + bounds,
                                         url], capture_output=True)
            if downloaded.returncode == 0 and len(downloaded.stdout) == end - start:
                cache.write_bytes(downloaded.stdout)
                return downloaded.stdout
        raise IOError(f'Bad range response to {bounds}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', choices=['4', '6'])
    parser.add_argument('--extract', nargs='*', default=[])
    args = parser.parse_args()
    base = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC12181405.1/'
    name = f'41467_2025_59479_MOESM{args.archive}_ESM.zip'
    source = HTTPFile(base + name)
    with ZipFile(source) as archive:
        manifest = {'url': source.url, 'bytes': source.size, 'members': [
            {'file': info.filename, 'bytes': info.file_size,
             'compressed': info.compress_size, 'crc32': f'{info.CRC:08x}'}
            for info in archive.infolist()
        ]}
        Path(f'manifest-{args.archive}.json').write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest, indent=2), flush=True)
        for member in args.extract:
            data = archive.read(member)
            Path(Path(member).name).write_bytes(data)
            print(member, len(data), hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
