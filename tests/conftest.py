"""Shared test fixtures.

The suite runs without Shovill, Prokka, mlst, atb or a model server: small stand-in
programs (tests/stubs.py) and a scripted model server (tests/mock_llm.py) take their place.
Tests that need the real tools are marked `realtools` and skip themselves when absent.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import stubs  # noqa: E402
from asmgate.app import App  # noqa: E402
from asmgate.config import load_config  # noqa: E402



def pytest_collection_modifyitems(config, items):
    """Tests that need the real tools run only when asked for with `-m realtools`."""
    if "realtools" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="needs the real tools; run with: pytest -m realtools")
    for item in items:
        if "realtools" in item.keywords:
            item.add_marker(skip)


QUANTILES = [0, 0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5, 100]
# Made-up but plausible numbers. A test fixture, not AllTheBacteria data.
FIXTURE_PROFILE = {
    "species": "Staphylococcus aureus", "slug": "staphylococcus_aureus",
    "source": "test fixture (made-up values, not AllTheBacteria)", "built": "2026-01-01T00:00:00",
    "n_genomes": 50000, "quantiles": QUANTILES,
    "metrics": {
        "total_length": {"n": 50000, "q": [2.50e6, 2.62e6, 2.65e6, 2.69e6, 2.71e6, 2.73e6, 2.76e6, 2.80e6, 2.85e6,
                                           2.90e6, 2.93e6, 2.96e6, 3.00e6, 3.03e6, 3.30e6]},
        "contigs": {"n": 50000, "q": [8, 12, 14, 17, 20, 24, 33, 48, 70, 105, 140, 185, 260, 330, 1500]},
        "n50": {"n": 50000, "q": [3000, 20000, 30000, 45000, 60000, 80000, 130000, 200000, 320000, 520000,
                                  700000, 880000, 1.1e6, 1.3e6, 2.9e6]},
        "gc_percent": {"n": 50000, "q": [32.3, 32.5, 32.55, 32.6, 32.63, 32.66, 32.71, 32.76, 32.81, 32.86,
                                         32.89, 32.92, 32.97, 33.02, 33.4]},
    },
}


def write_assembly(path: Path, contig_lengths: list[int], gc: float = 0.3276, seed: int = 1,
                   coverages: list[float] | None = None) -> Path:
    """A random assembly with Shovill-style contig names."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    with open(path, "w") as handle:
        for index, length in enumerate(contig_lengths, 1):
            cov = coverages[index - 1] if coverages else 50.0
            handle.write(f">contig{index:05d} len={length} cov={cov} corr=0 sw=stub\n")
            seq = "".join(rng.choices("ACGT", weights=weights, k=length))
            for start in range(0, length, 60):
                handle.write(seq[start:start + 60] + "\n")
    return path


def typical_lengths(total: int = 2_800_000, contigs: int = 48) -> list[int]:
    """Contig lengths that sum to `total`, with a few large contigs (N50 near 250 kb)."""
    big = [250_000] * 8
    rest = total - sum(big)
    small = [rest // (contigs - 8)] * (contigs - 8)
    small[0] += rest - sum(small)
    return big + small


@pytest.fixture()
def stub_root(tmp_path: Path) -> Path:
    return stubs.install(tmp_path / "stubroot")


@pytest.fixture()
def home(tmp_path: Path, stub_root: Path, monkeypatch) -> Path:
    """An asmgate home with a config that points at the stand-in tools."""
    home = tmp_path / "home"
    (home / "profiles").mkdir(parents=True)
    (home / "profiles" / "staphylococcus_aureus.json").write_text(json.dumps(FIXTURE_PROFILE))
    (home / "config.toml").write_text(
        f'[tools]\nenv_prefix = ["{stub_root}"]\natb = "atb"\ncpus = 1\nram_gb = 4\n'
        '[gate]\nbackend = "review"\n[llm]\nbase_url = "http://127.0.0.1:9"\ntimeout_s = 5\n'
        '[agent]\natb_mcp = "off"\nunload_model_during_heavy_tools = "never"\n')
    monkeypatch.setenv("ASMGATE_HOME", str(home))
    monkeypatch.delenv("ASMGATE_CONFIG", raising=False)
    for name in ("ASMGATE_MODEL", "ASMGATE_BASE_URL", "ASMGATE_PROVIDER", "ASMGATE_GATE_BACKEND", "ASMGATE_GATE_MODE",
                 "ASMGATE_HINTS", "ASMGATE_REQUIRE_SESSION_GATE", "ASMGATE_MAX_WAIT_S", "ASMGATE_RUNNER",
                 "ASMGATE_STATE_STYLE", "STUB_SHOVILL_FAIL", "STUB_SHOVILL_LOWDEPTH", "STUB_PROKKA_FAIL", "STUB_DELAY",
                 "STUB_MLST_OLD", "ASMGATE_DEBUG"):
        monkeypatch.delenv(name, raising=False)
    return home


@pytest.fixture()
def app(home: Path) -> App:
    return App.create(load_config())


@pytest.fixture()
def reads(tmp_path: Path):
    """Factory: fake read files plus the assembly the stand-in Shovill will 'produce' from them."""

    def make(name: str, contig_lengths: list[int], gc: float = 0.3276, coverages=None) -> tuple[str, str]:
        directory = tmp_path / "reads"
        directory.mkdir(exist_ok=True)
        r1, r2 = directory / f"{name}_R1.fastq.gz", directory / f"{name}_R2.fastq.gz"
        r1.write_bytes(b"\x1f\x8b fake reads 1 " + name.encode())
        r2.write_bytes(b"\x1f\x8b fake reads 2 " + name.encode())
        write_assembly(Path(str(r1) + ".assembly.fa"), contig_lengths, gc=gc, coverages=coverages,
                       seed=sum(map(ord, name)))
        return str(r1), str(r2)

    return make
