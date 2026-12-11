"""Run one bounded, serialized GPU process and record all its occupied wall time."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time


FIELDS = ("run_id", "stage", "seed", "start_utc", "end_utc", "cap_s", "gpu_s", "status", "exit_code")
CAPS = {"E0": 1800, "E1": 7200, "E2": 5400, "E3": 9000, "E4": 5400, "E5": 5400, "E6": 7200, "E7": 1800}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("run_id")
    p.add_argument("stage", choices=CAPS)
    p.add_argument("cap", type=int)
    p.add_argument("log", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    with a.ledger.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exists = a.ledger.exists()
        entries = list(csv.DictReader(a.ledger.open())) if exists else []
        assert a.run_id not in {r["run_id"] for r in entries}
        assert all(r["status"] != "RUNNING" for r in entries), "inspect unfinished prior reservation"
        used = lambda rows: sum(float(r["gpu_s"]) for r in rows)
        allowance = min(43200 - used(entries), CAPS[a.stage] - used(r for r in entries if r["stage"] == a.stage))
        assert 40 < a.cap <= allowance
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                       text=True).strip()
        if busy:
            raise RuntimeError("GPU already has a compute process")
        started = datetime.now(timezone.utc).isoformat()
        reserved = dict(run_id=a.run_id, stage=a.stage, seed=7, start_utc=started, end_utc="",
                        cap_s=a.cap, gpu_s=a.cap, status="RUNNING", exit_code="")

        def write(rows):
            tmp = a.ledger.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                writer.writeheader()
                writer.writerows(rows)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(a.ledger)

        write([*entries, reserved])
        t = time.monotonic()
        status = "FAILED"
        code = 1
        try:
            with a.log.open("x") as log:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LW_ARM_SECONDS=str(a.cap-20), PYTHONUNBUFFERED="1")
                process = subprocess.Popen(a.command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                try:
                    code = process.wait(timeout=a.cap-10)
                    status = "PASS" if code == 0 else "FAILED"
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    status, code = "TIMEOUT", 124
        finally:
            row = dict(reserved, end_utc=datetime.now(timezone.utc).isoformat(),
                       gpu_s=f"{time.monotonic()-t:.3f}", status=status, exit_code=code)
            write([*entries, row])
        raise SystemExit(code)


if __name__ == "__main__":
    main()
