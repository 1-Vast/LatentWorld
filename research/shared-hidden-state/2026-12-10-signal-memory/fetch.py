"""Retrieve the author's Fig. 4 data and check each published Git blob ID."""
import argparse
import base64
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = 'a1e30191aec6373194c8609f1a342915e8c8c773'
ROOT = f'https://raw.githubusercontent.com/idse/BMPintegral/{REVISION}/figures/level_duration_integral_thresholds'
FILES = {
    '220609/allSignalData.mat':'73900e02bea3534fb39b812545bac0bf7fff10b7',
    '220609/combinedExpressionData.mat':'49cad002cc92cdfcbda6f98a8d249c41fdf800ad',
    '220609/ControlConditionsIF.mat':'a2fffcabb4d10f3d6ac04d798e0f02d933b82422',
    '220629/allSignalData.mat':'0ae73ed19313eab75b315b2f47aade67338a19fc',
    '220629/combinedExpressionData.mat':'b2dd47836567abbe0f5f95915cb97e205a63cf75',
    '220629/ControlConditionsIF.mat':'4983bce849cc866007c0aa66aa39434cf03e3170',
    '220812/allSignalData.mat':'7267109e051b64a9c656b598260819a9954a2f90',
    '220812/combinedExpressionData.mat':'4c61e9b5c748b66ff3854d05707350ffdf5f3a62',
    '220812/ControlConditionsIF.mat':'709aa74c346d9809b1d88b9a8a830e1eba00e9f2',
    'fig4Combined.m':'9299c8f7c5371f1ce4af68fa147f635ce72b91c6'
}


def digest(buf):
    return hashlib.sha1(f'blob {len(buf)}\0'.encode()+buf).hexdigest()


def retrieve(name):
    urls = [
        'https://api.github.com/repos/idse/BMPintegral/git/blobs/'+FILES[name],
        ROOT+'/'+name,
        f'https://cdn.jsdelivr.net/gh/idse/BMPintegral@{REVISION}/figures/level_duration_integral_thresholds/'+name
    ]
    failures = []
    for retry in range(3):
        for url in urls:
            try:
                req = Request(url, headers={'User-Agent':'LatentCellWorld-research',
                                            'Accept':'application/vnd.github.raw+json'})
                with urlopen(req, timeout=22) as stream:
                    data = stream.read()
                if data.startswith(b'{'):
                    data = base64.b64decode(json.loads(data)['content'])
                if digest(data) != FILES[name]:
                    raise ValueError('Git blob hash mismatch')
                return data
            except (OSError, ValueError, KeyError) as exc:
                failures.append(str(exc))
        time.sleep(1 + retry)
    raise RuntimeError(f'Could not fetch {name}: {failures}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    args = p.parse_args()
    for name, expected in FILES.items():
        dest = args.output/name
        if dest.exists() and digest(dest.read_bytes()) == expected:
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        data = retrieve(name)
        part = dest.with_suffix(dest.suffix+'.part')
        part.write_bytes(data)
        part.replace(dest)
        print(name,len(data),flush=True)
