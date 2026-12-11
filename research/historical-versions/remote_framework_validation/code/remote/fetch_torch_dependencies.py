from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
import zipfile

run = Path(sys.argv[1])
wheel = next((run / 'wheels').glob('torch-*.whl'))
with zipfile.ZipFile(wheel) as zip_file:
    filename = next(name for name in zip_file.namelist() if name.endswith('.dist-info/METADATA'))
    dependencies = zip_file.read(filename).decode().splitlines()
requirements = [line.split(' (==', 1)[0].removeprefix('Requires-Dist: ') + '=='
                + line.split(' (==', 1)[1].split(')', 1)[0] for line in dependencies
                if line.startswith(('Requires-Dist: nvidia-', 'Requires-Dist: triton '))]
wheel_dir = run / 'dependency_wheels'
wheel_dir.mkdir(exist_ok=True)
chunk_size = 32 * 1024 ** 2


def identify(requirement):
    name, version = requirement.split('==')
    with urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=25) as response:
        files = json.load(response)['urls']
    return next(file for file in files if 'manylinux' in file['filename'] and
                file['filename'].endswith('x86_64.whl') and
                ('-py3-none-' in file['filename'] or '-cp310-cp310-' in file['filename']))


def fetch(record, start):
    end = min(start + chunk_size, record['size']) - 1
    path = wheel_dir / f"{record['filename']}.{start:012d}.part"
    if path.exists() and path.stat().st_size == end - start + 1:
        return
    url = record['url'].replace('https://files.pythonhosted.org/', 'https://mirrors.aliyun.com/pypi/')
    subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '240', '--range',
                    f'{start}-{end}', '--output', str(path), url], check=True)
    if path.stat().st_size != end - start + 1:
        raise RuntimeError(f'Incomplete range for {path}')
    print(path.name, flush=True)


with ThreadPoolExecutor(max_workers=18) as executor:
    records = list(executor.map(identify, requirements))
    work = [executor.submit(fetch, record, start) for record in records
            for start in range(0, record['size'], chunk_size)]
    for future in work:
        future.result()
for record in records:
    path = wheel_dir / record['filename']
    digest = sha256()
    with path.open('wb') as output:
        for part in sorted(wheel_dir.glob(f'{path.name}.*.part')):
            with part.open('rb') as source:
                while data := source.read(4 * 1024 ** 2):
                    digest.update(data)
                    output.write(data)
    if digest.hexdigest() != record['digests']['sha256']:
        raise RuntimeError(f'SHA-256 mismatch for {path.name}')
    print(f'SHA-256 verified {path.name}', flush=True)
(wheel_dir / 'verified.json').write_text(json.dumps(records, indent=2) + '\n')
