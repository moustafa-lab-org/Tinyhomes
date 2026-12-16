"""Finding and launching the external programs (Shovill, Prokka, mlst, CheckM2, atb).

Two ways to run them:
  native  the program is in one of the configured conda prefixes or on PATH
  docker  the program runs inside its container image, with the input and output
          folders mounted at the same paths so no path translation is needed
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from .config import Config


class UserError(Exception):
    """A problem the caller can fix. `fix` says how, in one line."""

    def __init__(self, message: str, fix: str = ""):
        super().__init__(message)
        self.message = message
        self.fix = fix

    def as_dict(self) -> dict:
        out = {"status": "error", "error": self.message}
        if self.fix:
            out["fix"] = self.fix
        return out


def system_ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        return 8.0


def default_cpus(cfg: Config) -> int:
    configured = int(cfg.get("tools.cpus", 0) or 0)
    if configured > 0:
        return configured
    count = os.cpu_count() or 1
    return count - 1 if count > 2 else count


def default_ram_gb(cfg: Config) -> int:
    configured = int(cfg.get("tools.ram_gb", 0) or 0)
    if configured > 0:
        return configured
    return int(max(4, min(32, system_ram_gb() // 2)))


_INSTALL_HINT = (
    "Install the tools (see README, 'Install') or point [tools] env_prefix in config.toml "
    "at the conda environment that has them. `asmgate doctor` shows what is missing."
)


class Tools:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.runner = str(cfg.get("tools.runner", "native"))
        if self.runner not in {"native", "docker"}:
            raise UserError(f"tools.runner must be 'native' or 'docker', not '{self.runner}'")
        prefixes = cfg.get("tools.env_prefix") or []
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        self.prefixes = [Path(p).expanduser() for p in prefixes if p]
        self._versions: dict[str, str] = {}

    # -- discovery -------------------------------------------------------------------
    def find(self, exe: str) -> str | None:
        """Absolute path of a program: configured conda prefixes first, then PATH, then ~/.local/bin.

        ~/.local/bin is where the AllTheBacteria installer puts `atb` by default, and programs
        started by a desktop app (an MCP client, for instance) often do not have it on PATH.
        """
        for prefix in self.prefixes:
            candidate = prefix / "bin" / exe
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        found = shutil.which(exe)
        if found:
            return found
        candidate = Path.home() / ".local" / "bin" / exe
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None

    def _path_value(self, exe_path: str | None) -> str:
        parts: list[str] = []
        if exe_path:
            parts.append(str(Path(exe_path).parent))
        parts.extend(str(prefix / "bin") for prefix in self.prefixes)
        parts.append(os.environ.get("PATH", ""))
        seen: list[str] = []
        for part in os.pathsep.join(parts).split(os.pathsep):
            if part and part not in seen:
                seen.append(part)
        return os.pathsep.join(seen)

    def available(self, tool: str) -> bool:
        if self.runner == "docker" and tool in {"shovill", "prokka", "mlst"}:
            return self.find(str(self.cfg.get("tools.docker.binary", "docker"))) is not None
        return self.find(tool) is not None

    # -- command construction --------------------------------------------------------
    def command(self, tool: str, args: list[str], *, read_dirs: tuple[Path, ...] = (),
                write_dirs: tuple[Path, ...] = ()) -> tuple[list[str], dict[str, str]]:
        """Return (argv, environment overrides) for running `tool` with `args`."""
        if self.runner == "docker" and tool in {"shovill", "prokka", "mlst"}:
            return self._docker_command(tool, args, read_dirs, write_dirs), {}
        exe = self.find(tool)
        if exe is None:
            raise UserError(f"The program '{tool}' was not found.", _INSTALL_HINT)
        return [exe, *args], {"PATH": self._path_value(exe)}

    def _docker_command(self, tool: str, args: list[str], read_dirs: tuple[Path, ...],
                        write_dirs: tuple[Path, ...]) -> list[str]:
        docker = self.find(str(self.cfg.get("tools.docker.binary", "docker")))
        if docker is None:
            raise UserError("tools.runner is 'docker' but docker was not found.",
                            "Install Docker Desktop (or set tools.runner = \"native\").")
        image = self.cfg.get(f"tools.docker.{tool}")
        if not image:
            raise UserError(f"No container image configured for {tool} ([tools.docker]).")
        cmd = [docker, "run", "--rm", "--platform", str(self.cfg.get("tools.docker.platform", "linux/amd64")),
               "-e", "HOME=/tmp"]
        if hasattr(os, "getuid"):
            cmd += ["-u", f"{os.getuid()}:{os.getgid()}"]
        writable = []
        for directory in write_dirs:
            directory = Path(directory).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            if directory not in writable:
                writable.append(directory)
        for directory in writable:
            cmd += ["-v", f"{directory}:{directory}"]
        mounted = set(writable)
        for directory in read_dirs:
            directory = Path(directory).resolve()
            if directory in mounted or any(parent in mounted for parent in directory.parents):
                continue
            mounted.add(directory)
            cmd += ["-v", f"{directory}:{directory}:ro"]
        return [*cmd, str(image), tool, *args]

    # -- versions --------------------------------------------------------------------
    def version(self, tool: str) -> str:
        """Version string used in result records and cache keys ('unknown' if it cannot be read)."""
        if tool in self._versions:
            return self._versions[tool]
        if self.runner == "docker" and tool in {"shovill", "prokka", "mlst"}:
            value = f"docker:{self.cfg.get(f'tools.docker.{tool}')}"
        else:
            value = "unknown"
            exe = self.find(tool)
            if exe is not None:
                try:
                    proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60,
                                          env={**os.environ, "PATH": self._path_value(exe)},
                                          stdin=subprocess.DEVNULL)
                    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
                        # Skip unrelated chatter (e.g. Java option notices) before the version line.
                        if tool.lower() in line.lower() or re.fullmatch(r"\s*v?\d+\.\d+(\.\d+)?\s*", line):
                            match = re.search(r"\d+\.\d+(?:\.\d+)?", line)
                            if match:
                                value = match.group(0)
                                break
                except (OSError, subprocess.SubprocessError):
                    value = "unknown"
        self._versions[tool] = value
        return value


def tail_text(path: Path, max_lines: int = 12, max_chars: int = 1200) -> str:
    """Last lines of a log file, trimmed so it stays small in a tool result."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 16384))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    lines = [line for line in lines if "JAVA_TOOL_OPTIONS" not in line]
    out = "\n".join(line[:300] for line in lines[-max_lines:])
    return out[-max_chars:]
