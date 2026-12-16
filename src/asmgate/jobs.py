"""Background jobs for the slow steps (assembly, annotation).

A tool call starts a job and waits for it up to a limit. If the limit passes, the caller
gets a job id and can ask again with job_status; the job keeps running either way.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class JobManager:
    def __init__(self, jobs_dir: Path):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._procs: dict[str, subprocess.Popen] = {}

    def submit(self, kind: str, cmd: list[str], *, env_overrides: dict[str, str] | None = None,
               cwd: str | None = None, key: str = "", meta: dict | None = None) -> str:
        job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        directory = self.jobs_dir / job_id
        directory.mkdir(parents=True)
        spec = {"id": job_id, "kind": kind, "cmd": cmd, "cwd": cwd, "env_overrides": env_overrides or {},
                "key": key, "meta": meta or {}, "started": time.time()}
        (directory / "job.json").write_text(json.dumps(spec, indent=1))
        proc = subprocess.Popen([sys.executable, "-m", "asmgate.jobrunner", str(directory)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        (directory / "runner.pid").write_text(str(proc.pid))
        self._procs[job_id] = proc
        return job_id

    def directory(self, job_id: str) -> Path:
        # Job ids are generated here; refuse anything that could step outside jobs_dir.
        if not job_id or "/" in job_id or "\\" in job_id or job_id.startswith("."):
            raise KeyError(job_id)
        directory = self.jobs_dir / job_id
        if not (directory / "job.json").is_file():
            raise KeyError(job_id)
        return directory

    def get(self, job_id: str) -> dict:
        """Job spec plus 'state': running | done | lost, and exit_code / seconds when done."""
        directory = self.directory(job_id)
        job = json.loads((directory / "job.json").read_text())
        job["log"] = str(directory / "log.txt")
        status_file = directory / "status.json"
        if status_file.is_file():
            job.update(json.loads(status_file.read_text()))
            job["state"] = "done"
            proc = self._procs.pop(job_id, None)
            if proc is not None:
                proc.poll()
            return job
        proc = self._procs.get(job_id)
        if proc is not None:
            alive = proc.poll() is None
        else:
            try:
                alive = _pid_alive(int((directory / "runner.pid").read_text().strip()))
            except (OSError, ValueError):
                alive = False
        if not alive and status_file.is_file():  # finished between the two checks
            return self.get(job_id)
        job["state"] = "running" if alive else "lost"
        job["elapsed_s"] = round(time.time() - job["started"], 1)
        return job

    async def wait(self, job_id: str, timeout_s: float | None) -> dict:
        """Wait until the job ends or the timeout passes (None = no limit)."""
        deadline = None if timeout_s is None else time.time() + max(0.0, timeout_s)
        delay = 0.2
        while True:
            job = self.get(job_id)
            if job["state"] != "running":
                return job
            if deadline is not None and time.time() >= deadline:
                return job
            await asyncio.sleep(delay)
            delay = min(2.0, delay * 1.5)

    def recent(self, limit: int = 10) -> list[dict]:
        jobs = []
        for directory in sorted(self.jobs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (directory / "job.json").is_file():
                jobs.append(self.get(directory.name))
            if len(jobs) >= limit:
                break
        return jobs
