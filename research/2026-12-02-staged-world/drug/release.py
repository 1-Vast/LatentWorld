"""Create or verify the file inventory for the published research subdirectory."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    manifest=HERE/'release-manifest.json'
    files={}
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path!=manifest:
            with path.open('rb') as stream:
                files[path.name]=dict(bytes=path.stat().st_size,sha256=hashlib.file_digest(stream,'sha256').hexdigest())
    if args.write:
        manifest.write_text(json.dumps(files,indent=2)+'\n',encoding='utf8')
    else:
        assert files==json.loads(manifest.read_text()),'File inventory or bytes differ'
    print(f'Checked {len(files)} research files, {sum(v["bytes"] for v in files.values())} bytes.')

if __name__=='__main__':
    main()
