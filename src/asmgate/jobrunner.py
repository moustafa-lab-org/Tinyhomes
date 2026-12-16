"""Runs one long job in its own process: python -m asmgate.jobrunner <job_dir>

Started detached by JobManager so the job survives the MCP server being restarted (a
client closing the connection must not kill a half-finished assembly). Writes the log to
<job_dir>/log.txt and, when the program ends, the outcome to <job_dir>/status.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main(job_dir: str) -> int:
    directory = Path(job_dir)
    spec = json.loads((directory / "job.json").read_text())
    env = dict(os.environ)
    env.update(spec.get("env_overrides") or {})
    started = time.time()
    code = 1
    with open(directory / "log.txt", "ab") as log:
        try:
            proc = subprocess.Popen(spec["cmd"], cwd=spec.get("cwd") or None, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            (directory / "child.pid").write_text(str(proc.pid))
            code = proc.wait()
        except FileNotFoundError as err:
            log.write(f"\n[asmgate] could not start: {err}\n".encode())
            code = 127
        except Exception as err:  # noqa: BLE001 - the outcome must always be recorded
            log.write(f"\n[asmgate] job runner error: {err!r}\n".encode())
            code = 126
    status = {"exit_code": code, "ended": time.time(), "seconds": round(time.time() - started, 1)}
    tmp = directory / "status.json.tmp"
    tmp.write_text(json.dumps(status))
    os.replace(tmp, directory / "status.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
