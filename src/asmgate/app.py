"""The pieces every command needs, bundled once."""
from __future__ import annotations

import secrets
from dataclasses import dataclass

from .config import Config, load_config
from .jobs import JobManager
from .store import Store
from .tools import Tools


@dataclass
class App:
    cfg: Config
    tools: Tools
    store: Store
    jobs: JobManager
    session: str

    @classmethod
    def create(cls, cfg: Config | None = None) -> "App":
        cfg = cfg or load_config()
        cfg.ensure_dirs()
        return cls(cfg=cfg, tools=Tools(cfg), store=Store(cfg.home / "state.sqlite"),
                   jobs=JobManager(cfg.home / "jobs"), session=secrets.token_hex(6))

    @property
    def hints(self) -> bool:
        return bool(self.cfg.get("server.hints", True))

    def with_hint(self, result: dict, text: str) -> dict:
        """Add the 'next' line when hints are on (the benchmark can switch them off)."""
        if self.hints and text:
            result["next"] = text
        return result
