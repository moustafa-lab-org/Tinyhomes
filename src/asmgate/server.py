"""The MCP server.  Start it with:  asmgate-mcp   (or: python -m asmgate.server)

Six tools, written for small models: few arguments, fixed choices where possible,
compact JSON results, and errors that say how to fix the call.
"""
from __future__ import annotations

import asyncio
import json
from typing import Annotated, Literal

from pydantic import Field

from . import steps
from .app import App
from .mcp_compat import make_server
from .tools import UserError

INSTRUCTIONS = (
    "Tools for taking bacterial sequencing reads to an annotated genome with a quality check in between. "
    "Order: assemble -> assembly_qc -> qc_gate -> annotate. annotate only works when qc_gate returned "
    "decision 'proceed'; if it returned 'stop' or 'review', do not annotate and tell the user why. "
    "run_mlst can be used on any assembly. Report only values that appear in tool results."
)


def _reply(result: dict) -> str:
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False)


async def _guard(awaitable) -> str:
    """Turn every failure into a result the model can read and act on."""
    try:
        return _reply(await awaitable)
    except UserError as err:
        return _reply(err.as_dict())
    except Exception as err:  # noqa: BLE001
        return _reply({"status": "error", "error": f"{err.__class__.__name__}: {str(err)[:300]}"})


def build_server(app: App | None = None):
    app = app or App.create()
    server = make_server("asmgate", INSTRUCTIONS)

    def wait_limit() -> float:
        return float(app.cfg.get("server.max_wait_s", 3600))

    @server.tool(description="Assemble paired-end Illumina reads into contigs with Shovill. Takes several minutes. "
                             "Returns the path of the assembly FASTA file.")
    async def assemble(
        sample_id: Annotated[str, Field(description="Short name for the sample, e.g. S1 (letters, digits, . _ -)")],
        r1: Annotated[str, Field(description="Path of the forward reads FASTQ (R1), .fastq.gz or .fq.gz")],
        r2: Annotated[str, Field(description="Path of the reverse reads FASTQ (R2)")],
        species: Annotated[str, Field(description="Species if the user stated it, e.g. Staphylococcus aureus. "
                                                  "Leave empty otherwise.")] = "",
        assembler: Annotated[Literal["spades", "skesa", "megahit"],
                             Field(description="Assembler to use. Leave as spades unless told otherwise.")] = "spades",
    ) -> str:
        return await _guard(steps.assemble(app, sample_id, r1, r2, assembler, species, wait_s=wait_limit()))

    @server.tool(description="Measure an assembly (size, contig count, N50, GC, coverage evenness) and compare it with "
                             "high-quality genomes of the same species from AllTheBacteria. Returns worded findings.")
    async def assembly_qc(
        assembly: Annotated[str, Field(description="Path of the assembly FASTA, as returned by assemble")],
        species: Annotated[str, Field(description="Species name if known, e.g. Staphylococcus aureus. "
                                                  "Leave empty to infer it from MLST.")] = "",
    ) -> str:
        return await _guard(asyncio.to_thread(steps.assembly_qc, app, assembly, species))

    @server.tool(description="Decide whether an assembly may go on to annotation. Returns decision = proceed, stop "
                             "or review, with the reason. annotate only works after this returns proceed.")
    async def qc_gate(
        assembly: Annotated[str, Field(description="Path of the assembly FASTA")],
        species: Annotated[str, Field(description="Species name if known; leave empty otherwise")] = "",
    ) -> str:
        return await _guard(asyncio.to_thread(steps.qc_gate, app, assembly, species))

    @server.tool(description="Annotate genes with Prokka. Only works for an assembly whose qc_gate decision is "
                             "proceed; otherwise it refuses. Takes several minutes.")
    async def annotate(
        assembly: Annotated[str, Field(description="Path of the assembly FASTA that passed qc_gate")],
        sample_id: Annotated[str, Field(description="Sample name; leave empty to reuse the one from assemble")] = "",
    ) -> str:
        return await _guard(steps.annotate(app, assembly, sample_id, wait_s=wait_limit()))

    @server.tool(description="Multi-locus sequence type (MLST) of an assembly: scheme, ST and allele numbers.")
    async def run_mlst(
        assembly: Annotated[str, Field(description="Path of the assembly FASTA")],
    ) -> str:
        return await _guard(asyncio.to_thread(steps.mlst, app, assembly))

    @server.tool(description="Wait for a long-running assemble or annotate job and return its result. Use the "
                             "job_id from a result whose status was 'running'.")
    async def job_status(
        job_id: Annotated[str, Field(description="The job_id from the earlier result")],
    ) -> str:
        return await _guard(steps.job_status(app, job_id, wait_s=wait_limit()))

    return server


def main() -> None:
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
