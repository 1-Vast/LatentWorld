import json
import resource
import runpy
import sys
import time
from pathlib import Path

receipt, script, *args = sys.argv[1:]
sys.argv = [script, *args]
sys.path.insert(0, str(Path(script).resolve().parent))
start = time.monotonic()
status = 1
try:
    runpy.run_path(script, run_name='__main__')
    status = 0
finally:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    Path(receipt).write_text(json.dumps(dict(wall_s=time.monotonic()-start, cpu_s=usage.ru_utime+usage.ru_stime,
                                             peak_rss_kib=usage.ru_maxrss, cuda_visible='', exit_status=status,
                                             gpu_minutes=0, argv=sys.argv), indent=2)+'\n')
