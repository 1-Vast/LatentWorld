"""Check all registered exact-run receipts on the authorized result volume, read-only."""
import json
from pathlib import Path

from sources import sha


def check():
    receipts=sorted(Path('evidence').glob('*reproduction.json'))
    assert receipts
    files={}
    for record in receipts:
        meta=json.loads(record.read_text())
        assert meta['reproducible']
        stamp=record.with_name(record.name.replace('reproduction.json','artifacts.sha256'))
        assert sha(stamp)==meta['manifest']
        lines=stamp.read_text().splitlines()
        assert len(lines)==meta['exact']
        for line in lines:
            h,rel=line.split(None,1)
            p=Path(rel)
            assert not p.is_absolute() and '..' not in p.parts
            assert files.setdefault(p,h)==h,p
    total=shared=0
    for i,(p,h) in enumerate(sorted(files.items())):
        other=Path('replay')/p
        assert sha(p)==h,p
        if other.samefile(p):
            shared+=1
        else:
            assert sha(other)==h,other
        total+=p.stat().st_size
    return dict(receipts=len(receipts),unique=len(files),verified=len(files),bytes_per_tree=total,
                shared_inodes=shared,records={r.name:sha(r) for r in receipts})


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,indent=2))
