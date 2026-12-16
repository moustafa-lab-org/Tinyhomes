"""Configuration: built-in defaults, overridden by a TOML file, overridden by environment.

Lookup order for the file: $ASMGATE_CONFIG, then <home>/config.toml, where <home> is
$ASMGATE_HOME or ~/asmgate-work. Everything asmgate writes (runs, profiles, state) lives under
<home>.
"""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "paths": {"home": "~/asmgate-work"},
    "tools": {
        # "native": shovill / prokka / mlst are found in env_prefix or on PATH.
        # "docker": each tool runs in its container image (see [tools.docker]).
        "runner": "native",
        # Conda environment prefix(es) whose bin/ holds the tools, e.g.
        # "~/miniforge3/envs/asmgate-tools". Empty = use PATH.
        "env_prefix": [],
        "cpus": 0,     # 0 = all cores but one
        "ram_gb": 0,   # 0 = half of system memory (min 4, max 32); passed to shovill --ram
        "atb": "atb",  # AllTheBacteria CLI, used to build species profiles
        "atb_data_dir": "",
        "docker": {
            "binary": "docker",
            "platform": "linux/amd64",
            "shovill": "staphb/shovill:1.4.2",
            "prokka": "staphb/prokka:1.15.6",
            "mlst": "staphb/mlst:2.35.0",
        },
    },
    "assemble": {"assembler": "spades", "depth": 150, "extra_args": []},
    "annotate": {"kingdom": "Bacteria", "extra_args": []},
    "server": {
        # How long a tool call waits for a long job before handing back a job id.
        "max_wait_s": 3600,
        # Add a "next" line to every tool result telling the model what to call next.
        "hints": True,
        # Only honour gate decisions made by this server process (used by the benchmark
        # so one run cannot ride on another run's recorded pass).
        "require_session_gate": False,
    },
    "qc": {
        "infer_species_with_mlst": True,
        "min_profile_genomes": 30,
        "checkm2": "off",      # "off" | "on"  (needs the checkm2 program and its database)
        "checkm2_db": "",
    },
    "llm": {
        "provider": "ollama",                    # "ollama" | "openai" (any OpenAI-compatible server)
        "base_url": "http://localhost:11434",    # openai-compatible: e.g. http://localhost:8080/v1
        "model": "qwen3.5:9b",
        "num_ctx": 16384,
        "temperature": 0.0,
        "seed": 0,
        "timeout_s": 900,
        "think": False,          # thinking off: faster, and required for the probability readout
        "api_key_env": "",       # name of an environment variable holding an API key, if needed
        "keep_alive": "10m",
        "extra_body": {},        # merged into every request (openai provider)
    },
    "gate": {
        # rules_then_model: code decides the clear cases, the backend decides the rest.
        # rules_only:       borderline cases go to a person ("review").
        # model_only:       the backend decides everything except hard-limit failures
        #                   (for benchmarking the backend on its own).
        "mode": "rules_then_model",
        # llm_logprobs | llm_direct | logreg | laya | jev | openjev_nli | review
        "backend": "llm_logprobs",
        "model": "",             # empty = llm.model
        "proceed_threshold": 0.80,
        "stop_threshold": 0.20,
        "symmetrize": True,      # ask twice with the options swapped and average
        "state_style": "worded",  # "worded" (comparisons done in code) | "raw" (numbers only)
        "min_option_mass": 0.5,  # below this the probability readout is treated as unusable
        "rules": {
            # AllTheBacteria high-quality criteria (hard limits)
            "min_length": 100_000,
            "max_length": 15_000_000,
            "max_contigs": 2000,
            "min_n50": 2000,
            "min_completeness": 90.0,   # used only when CheckM2 was run
            "max_contamination": 5.0,
            # Hard limits against the species profile
            "length_ratio_stop": [0.5, 1.5],
            "gc_diff_stop": 5.0,        # percentage points from the species median
            # "Clear pass" band: percentiles of the species' high-quality genomes
            "clear_length_pct": [1.0, 99.0],
            "clear_contigs_max_pct": 95.0,
            "clear_n50_min_pct": 5.0,
            "clear_gc_pct": [1.0, 99.0],
            "clear_max_low_cov_fraction": 0.01,
            # assembly length / genome size Shovill estimated from the reads (used at 30x or more)
            "size_vs_reads_ratio": [0.7, 1.4],
        },
    },
    "agent": {
        "max_steps": 14,
        "max_tokens": 1024,      # cap on what the model may write in one turn (a runaway reply is cut here)
        "use_skill": True,
        # Free the model's memory while Shovill / Prokka run: "auto" (when the machine has
        # under 24 GB), "always" or "never". Ollama only.
        "unload_model_during_heavy_tools": "auto",
        "atb_mcp": "auto",       # "auto" (connect when `atb` is installed) | "on" | "off"
        "atb_tools": ["atb_mlst", "atb_info"],
    },
    "jev": {
        "base_url": "https://api.typesafe.ai/v1",
        "model": "jev-1.13.0",
        "api_key_env": "JEV_API_KEY",
        "noul_criteria": "auto",  # "auto" | "on" | "off": some gateways require true/false criteria
        "timeout_s": 60,
    },
    "laya": {
        "model": "convaiinnovations/laya",   # or a local fine-tuned checkpoint directory
        "subfolder": "",
        "device": "",
        "question": "noul",                  # "noul" (zero-shot) | "choice" (after laya-train)
    },
    "openjev": {
        "model": "AlexWortega/openjev",
        "subfolder": "",
        "device": "",
    },
}

_ENV = {
    "ASMGATE_HOME": ("paths.home", str),
    "ASMGATE_RUNNER": ("tools.runner", str),
    "ASMGATE_PROVIDER": ("llm.provider", str),
    "ASMGATE_BASE_URL": ("llm.base_url", str),
    "ASMGATE_MODEL": ("llm.model", str),
    "ASMGATE_GATE_BACKEND": ("gate.backend", str),
    "ASMGATE_GATE_MODE": ("gate.mode", str),
    "ASMGATE_STATE_STYLE": ("gate.state_style", str),
    "ASMGATE_HINTS": ("server.hints", "bool"),
    "ASMGATE_REQUIRE_SESSION_GATE": ("server.require_session_gate", "bool"),
    "ASMGATE_MAX_WAIT_S": ("server.max_wait_s", int),
}


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _truthy(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    def __init__(self, data: dict[str, Any], source: str | None = None):
        self.data = data
        self.source = source

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        node = self.data
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    @property
    def home(self) -> Path:
        return Path(str(self.get("paths.home"))).expanduser().resolve()

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def profiles_dir(self) -> Path:
        return self.home / "profiles"

    def ensure_dirs(self) -> None:
        for path in (self.home, self.runs_dir, self.profiles_dir, self.home / "jobs", self.home / "logs"):
            path.mkdir(parents=True, exist_ok=True)

    def gate_model(self) -> str:
        return str(self.get("gate.model") or self.get("llm.model"))


def default_home() -> Path:
    return Path(os.environ.get("ASMGATE_HOME") or DEFAULTS["paths"]["home"]).expanduser()


def config_path() -> Path | None:
    explicit = os.environ.get("ASMGATE_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    candidate = default_home() / "config.toml"
    return candidate if candidate.is_file() else None


def load_config(path: str | os.PathLike | None = None, overrides: dict[str, Any] | None = None) -> Config:
    data = copy.deepcopy(DEFAULTS)
    file_path = Path(path).expanduser() if path else config_path()
    source = None
    if file_path is not None:
        if not file_path.is_file():
            raise FileNotFoundError(f"config file not found: {file_path}")
        with open(file_path, "rb") as handle:
            _merge(data, tomllib.load(handle))
        source = str(file_path)
    cfg = Config(data, source)
    for env_name, (dotted, kind) in _ENV.items():
        raw = os.environ.get(env_name)
        if raw is None or raw == "":
            continue
        cfg.set(dotted, _truthy(raw) if kind == "bool" else kind(raw))
    for dotted, value in (overrides or {}).items():
        cfg.set(dotted, value)
    return cfg
