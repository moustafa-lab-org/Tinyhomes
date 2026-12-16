"""End-to-end run with the real Shovill, Prokka and mlst.  Run with:  pytest -m realtools

Skipped unless asked for, and skipped when the tools are not installed. If they live in a
conda environment that is not active, point ASMGATE_TOOLS_PREFIX at it (several prefixes
can be given, separated by ':').

A random 300 kb sequence stands in for a genome: small enough to assemble and annotate in a
couple of minutes, and no species profile matches it, so the gate must send it to review.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
from pathlib import Path

import pytest

from asmgate import simulate, steps
from asmgate.app import App
from asmgate.config import load_config
from asmgate.fasta import file_sha256
from asmgate.pipeline import run_pipeline

pytestmark = pytest.mark.realtools

PREFIXES = [p for p in os.environ.get("ASMGATE_TOOLS_PREFIX", "").split(":") if p]


def _found(tool: str) -> bool:
    return bool(shutil.which(tool)) or any((Path(p) / "bin" / tool).is_file() for p in PREFIXES)


@pytest.mark.skipif(not all(_found(tool) for tool in ("shovill", "prokka", "mlst")),
                    reason="Shovill, Prokka and mlst are not all installed")
def test_real_assembly_gate_and_annotation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.toml").write_text(
        f"[tools]\nenv_prefix = {json.dumps(PREFIXES)}\n[gate]\nbackend = \"review\"\n")
    monkeypatch.setenv("ASMGATE_HOME", str(home))
    monkeypatch.delenv("ASMGATE_CONFIG", raising=False)
    app = App.create(load_config())

    rng = random.Random(42)
    genome = tmp_path / "genome.fa"
    genome.write_text(">random_genome\n" + "".join(rng.choices("ACGT", k=300_000)) + "\n")
    reads = simulate.simulate_reads(str(genome), str(tmp_path / "reads" / "rand"), depth=30, seed=1)

    held = run_pipeline(app, sample_id="rand", r1=reads["r1"], r2=reads["r2"])
    assert held["assemble"]["status"] == "done", held["assemble"]
    assert 270_000 < held["assemble"]["total_length"] < 310_000        # the assembly recovers the sequence
    assert held["assemble"]["contigs"] <= 20
    assert held["assembly_qc"]["hard_limits"] == "all passed"
    assert held["decision"] == "review" and held["annotated"] is False  # nothing to compare it with
    assert "annotate" not in held

    assembly = held["assembly"]
    refused = asyncio.run(steps.annotate(app, assembly, wait_s=None))
    assert refused["status"] == "refused"

    app.store.record_override(file_sha256(assembly), "proceed", "test", "random sequence, annotating on purpose")
    annotated = asyncio.run(steps.annotate(app, assembly, wait_s=None))
    assert annotated["status"] == "done", annotated
    assert annotated["summary"]["contigs"] == held["assemble"]["contigs"]
    assert annotated["summary"]["bases"] == held["assemble"]["total_length"]
    assert Path(annotated["files"]["gff"]).stat().st_size > 0

    typed = steps.mlst(app, assembly)
    assert typed["status"] == "done" and typed["st"] is None           # random DNA matches no scheme
