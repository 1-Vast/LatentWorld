"""Report verified source objects and pending bytes without counting sparse file holes."""
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

root=Path(sys.argv[1]).resolve()
specs=json.loads((root/"catalog/large-sources.json").read_text())
status=[]
for s in specs:
    p=Path(s["path"])
    if p.is_file() and p.stat().st_size==s["bytes"]:
        state="available"
        read=s["bytes"]
    else:
        read=0
        bitmap=p.with_suffix(".blocks")
        if bitmap.exists():
            with bitmap.open() as stream:
                _,size,_,block=json.loads(next(stream))
                for line in stream:
                    if line.endswith("\n"):
                        i,_=json.loads(line)
                        read+=min(block,size-i*block)
        state="partial" if read else "pending"
    status.append(dict(dataset=s["dataset_id"],state=state,expected=s["bytes"],bytes_received=read))
jobs={}
for name in ("sea","queue","finalize"):
    pid=int((root/f"logs/{name}.pid").read_text())
    proc=Path(f"/proc/{pid}/cmdline")
    jobs[name]=bool(proc.exists() and str(pid) and
                    any(k in proc.read_bytes() for k in [b"fetch_census.py",b"fetch_remaining.py",b"finalize_large.py"]))
record=dict(checked_utc=datetime.now(timezone.utc).isoformat(),sources=status,processes=jobs,
            bytes_received=sum(s["bytes_received"] for s in status),
            bytes_required=sum(s["expected"] for s in status),
            large_verified=(root/"catalog/large_verification.json").is_file())
tmp=root/f"catalog/status.{os.getpid()}.tmp"
tmp.write_text(json.dumps(record,indent=2)+"\n")
tmp.replace(root/"catalog/status.json")
print(record["checked_utc"], record["bytes_received"],record["bytes_required"],jobs,record["large_verified"])
