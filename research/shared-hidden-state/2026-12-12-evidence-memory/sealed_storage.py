"""Store identical newly generated, completed prediction archives once on the remote volume."""
import json
import os
from pathlib import Path
import stat
import sys
import uuid

from sources import sha,write


def pair(name,digest):
    root=Path.cwd().resolve()
    rel=Path(name)
    assert root.name=='lcw_evidence_memory_20261212.hjNxgV'
    assert not rel.is_absolute() and '..' not in rel.parts
    assert rel.parts[0]=='studies' and rel.suffix=='.npz'
    a=root/rel
    b=root/'replay'/rel
    assert all(p==p.resolve() and stat.S_ISREG(p.stat().st_mode) for p in (a,b))
    assert sha(a)==sha(b)==digest
    if not a.samefile(b):
        original=a.stat()
        duplicate=b.stat()
        assert original.st_nlink==duplicate.st_nlink==1
        assert original.st_size==duplicate.st_size and original.st_dev==duplicate.st_dev
        tmp=b.with_name('.sealed-'+uuid.uuid4().hex)
        os.link(a,tmp,follow_symlinks=False)
        assert b.stat()==duplicate and tmp.samefile(a)
        os.replace(tmp,b)
        a.chmod(0o444)
    assert a.samefile(b) and a.stat().st_nlink==2 and sha(b)==digest
    return dict(archive=name,sha256=digest,bytes=b.stat().st_size)


if __name__=='__main__':
    names=sys.argv[1:]
    assert names and set(names)<={'pilot','first','new','fresh4'}
    for tag in names:
        if tag in ('pilot','first','new'):
            items=json.loads(Path('log/'+('first' if tag=='pilot' else tag)+'_extents.json').read_text())
            entries={name:s for name,n,s in items if name.startswith('studies/') and name.endswith('.npz')}
        else:
            assert Path('log/verify_fresh4.done').exists()
            rows=Path('evidence/fresh4_artifacts.sha256').read_text().splitlines()
            entries={name:s for s,name in (item.split('  ',1) for item in rows)
                     if name.startswith('studies/') and name.endswith('.npz') and Path(name).stat().st_size>1048576}
        if tag=='pilot':
            key=max(entries,key=lambda p:Path(p).stat().st_size)
            entries={key:entries[key]}
        result=Path('evidence/sealed_'+tag+'.json')
        assert not result.exists()
        files=[pair(n,h) for n,h in sorted(entries.items())]
        total=sum(x['bytes'] for x in files)
        print(tag,len(files),total,flush=True)
        write(result,dict(total_bytes=total,files=files))
