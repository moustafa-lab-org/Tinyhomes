"""The pipeline steps, shared by the MCP server, the no-model pipeline and the benchmark.

Every step returns a small dict that is safe to hand to a language model: a status, the
few values that matter, and (when hints are on) what to do next.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import re
from pathlib import Path

from . import gate as gate_mod
from . import profiles
from . import qc as qc_mod
from .fasta import assembly_stats, file_sha256, fingerprint
from .mlst import run_mlst
from .qc import shovill_log_info
from .tools import UserError, default_cpus, default_ram_gb, tail_text

ASSEMBLERS = ("spades", "skesa", "megahit")
_SAMPLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_READ_SUFFIXES = (".fastq", ".fq", ".fastq.gz", ".fq.gz")
_FASTA_SUFFIXES = (".fa", ".fasta", ".fna", ".fa.gz", ".fasta.gz", ".fna.gz")


# -- input checks --------------------------------------------------------------------
def clean_sample_id(sample_id: str) -> str:
    sample_id = (sample_id or "").strip()
    if not _SAMPLE.match(sample_id):
        raise UserError(f"sample_id '{sample_id}' is not usable.",
                        "Use 1-64 letters, digits, dots, dashes or underscores, starting with a letter or digit.")
    return sample_id


def input_file(path: str, suffixes: tuple[str, ...], what: str) -> Path:
    if not path or not str(path).strip():
        raise UserError(f"No {what} path was given.", f"Pass the full path of the {what} file.")
    candidate = Path(str(path).strip()).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise UserError(f"The {what} file does not exist: {candidate}",
                        "Check the path. Use the exact path returned by the previous tool or given by the user.")
    if not candidate.name.lower().endswith(suffixes):
        raise UserError(f"{candidate.name} does not look like a {what} file.",
                        f"Expected a name ending in one of: {', '.join(suffixes)}.")
    if candidate.stat().st_size == 0:
        raise UserError(f"The {what} file is empty: {candidate}")
    return candidate


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _max_wait(app, wait_s: float | None) -> float | None:
    """None = wait for as long as it takes (pipeline). Otherwise the server's limit applies."""
    if wait_s is None:
        return None
    return max(0.0, min(float(wait_s), float(app.cfg.get("server.max_wait_s", 3600))))


# -- jobs ----------------------------------------------------------------------------
async def _start_or_join(app, kind: str, key: str, cmd: list[str], env: dict, meta: dict,
                         wait_s: float | None) -> dict:
    """Reuse a cached result or a running job for the same inputs; otherwise start one."""
    cached = app.store.cache_get(key)
    if cached and all(Path(p).exists() for p in cached.get("_must_exist", [])):
        return _respond(app, kind, {**cached, "cached": True})
    for job_id in app.store.jobs_for_key(key):
        try:
            if app.jobs.get(job_id)["state"] == "running":
                return await _finish(app, job_id, wait_s)
        except KeyError:
            continue
    job_id = app.jobs.submit(kind, cmd, env_overrides=env, key=key, meta=meta)
    app.store.job_add(job_id, key, kind)
    return await _finish(app, job_id, wait_s)


def _public(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


_NEXT = {
    "assemble": "Call assembly_qc with this assembly path (and the species, if the user gave one).",
    "annotate": "Report the annotation summary and where the files are.",
}


def _respond(app, kind: str, result: dict) -> dict:
    out = _public(result)
    return app.with_hint(out, _NEXT[kind]) if out.get("status") == "done" else out


async def _finish(app, job_id: str, wait_s: float | None) -> dict:
    job = await app.jobs.wait(job_id, _max_wait(app, wait_s))
    if job["state"] == "running":
        return app.with_hint({"status": "running", "job_id": job_id, "step": job["kind"],
                              "elapsed_s": job["elapsed_s"]},
                             f"Still working. Call job_status with job_id \"{job_id}\" to wait for the result.")
    if job["state"] == "lost":
        return {"status": "failed", "job_id": job_id, "step": job["kind"],
                "error": "The job stopped without reporting a result (the computer may have slept or restarted).",
                "fix": f"Call {job['kind']} again with the same arguments."}
    result = _FINALIZERS[job["kind"]](app, job)
    if result.get("status") == "done":
        app.store.cache_put(job["key"], job["kind"], result)
    return _respond(app, job["kind"], result)


async def job_status(app, job_id: str, wait_s: float | None = 0) -> dict:
    try:
        app.jobs.get(job_id)
    except KeyError:
        recent = [job["id"] for job in app.jobs.recent(5)]
        raise UserError(f"There is no job with id '{job_id}'.",
                        f"Use the job_id from the earlier result. Recent jobs: {recent or 'none'}.") from None
    return await _finish(app, job_id, wait_s)


# -- assemble ------------------------------------------------------------------------
async def assemble(app, sample_id: str, r1: str, r2: str, assembler: str = "", species: str = "",
                   wait_s: float | None = None) -> dict:
    sample = clean_sample_id(sample_id)
    reads1 = input_file(r1, _READ_SUFFIXES, "read 1 FASTQ")
    reads2 = input_file(r2, _READ_SUFFIXES, "read 2 FASTQ")
    if reads1 == reads2:
        raise UserError("r1 and r2 are the same file.", "Pass the forward reads as r1 and the reverse reads as r2.")
    assembler = (assembler or str(app.cfg.get("assemble.assembler", "spades"))).strip().lower()
    if assembler not in ASSEMBLERS:
        raise UserError(f"Unknown assembler '{assembler}'.", f"Use one of: {', '.join(ASSEMBLERS)}.")
    outdir = app.cfg.runs_dir / sample / f"assembly-{assembler}"
    outdir.parent.mkdir(parents=True, exist_ok=True)
    depth = int(app.cfg.get("assemble.depth", 150))
    extra = [str(x) for x in (app.cfg.get("assemble.extra_args") or [])]
    version = app.tools.version("shovill")
    args = ["--R1", str(reads1), "--R2", str(reads2), "--outdir", str(outdir), "--assembler", assembler,
            "--cpus", str(default_cpus(app.cfg)), "--ram", str(default_ram_gb(app.cfg)),
            "--depth", str(depth), "--force"]
    # With a known species, give Shovill the expected genome size. Its own estimate counts
    # k-mers seen more than ten times, which collapses on low-depth read sets.
    species = " ".join((species or "").split())
    profile = profiles.load_profile(app.cfg, species)
    genome_size = int(profiles.quantile(profile, "total_length", 50)) if profile else None
    if genome_size and "--gsize" not in extra:
        args += ["--gsize", str(genome_size)]
    args += extra
    cmd, env = app.tools.command("shovill", args, read_dirs=(reads1.parent, reads2.parent),
                                 write_dirs=(outdir.parent,))
    key = _key("assemble", version, assembler, depth, extra, genome_size, fingerprint(reads1), fingerprint(reads2),
               str(outdir))
    meta = {"sample_id": sample, "outdir": str(outdir), "assembler": assembler, "tool": f"shovill {version}",
            "genome_size_given": genome_size}
    return await _start_or_join(app, "assemble", key, cmd, env, meta, wait_s)


def _genome_size_in_log(log: Path) -> int | None:
    """The genome size Shovill settled on, read from the job's captured output."""
    try:
        with open(log, "rt", errors="replace") as handle:
            for line in handle:
                match = re.search(r"Using genome size (\d+)", line)
                if match:
                    return int(match.group(1))
    except OSError:
        pass
    return None


def _finalize_assemble(app, job: dict) -> dict:
    meta = job["meta"]
    outdir = Path(meta["outdir"])
    contigs = outdir / "contigs.fa"
    if job["exit_code"] != 0 or not contigs.is_file():
        log_tail = tail_text(Path(job["log"]))
        fix = "Read the log for the cause."
        lowered = log_tail.lower()
        guessed_size = _genome_size_in_log(Path(job["log"]))
        if job["exit_code"] == 127 or "could not start" in lowered:
            fix = "Shovill could not be started. Run `asmgate doctor` to check the installation."
        elif guessed_size and guessed_size < 100_000 and not meta.get("genome_size_given"):
            fix = (f"Shovill estimated a genome of only {guessed_size:,} bp from the reads, which usually means "
                   "very low read depth. Call assemble again with the species filled in (so the expected "
                   "genome size is used), or use more reads.")
        elif "memory" in lowered or job["exit_code"] in (137, -9):
            fix = "It ran out of memory. Try assembler=\"skesa\", or raise [tools] ram_gb if the machine has more."
        elif "not enough" in lowered or "no reads" in lowered:
            fix = "The read files may be too small or not paired. Check r1 and r2."
        return {"status": "failed", "step": "assemble", "sample_id": meta["sample_id"],
                "error": f"Shovill exited with code {job['exit_code']}.", "log_tail": log_tail,
                "log": job["log"], "fix": fix}
    stats = assembly_stats(contigs)
    if stats["contigs"] == 0:
        return {"status": "failed", "step": "assemble", "sample_id": meta["sample_id"],
                "error": "The assembly finished but produced no contigs.", "log": job["log"],
                "fix": "The reads are probably too few or too short. Check the input files."}
    result = {"status": "done", "sample_id": meta["sample_id"], "assembly": str(contigs),
              "assembler": meta["assembler"], "contigs": stats["contigs"], "total_length": stats["total_length"],
              **shovill_log_info(contigs), "seconds": job.get("seconds"), "tool": meta["tool"],
              "_must_exist": [str(contigs)]}
    return result


# -- QC and gate ---------------------------------------------------------------------
def assembly_qc(app, assembly: str, species: str = "") -> dict:
    path = input_file(assembly, _FASTA_SUFFIXES, "assembly FASTA")
    record = qc_mod.run_qc(app, path, species)
    return app.with_hint(qc_mod.brief(record), "Call qc_gate with this assembly path to get the decision.")


def qc_gate(app, assembly: str, species: str = "") -> dict:
    path = input_file(assembly, _FASTA_SUFFIXES, "assembly FASTA")
    species = " ".join((species or "").split())
    if not species:
        # keep a species the user stated at the QC step, so it need not be repeated here
        earlier = app.store.latest_qc(file_sha256(path)) or {}
        if earlier.get("species_source") == "user":
            species = earlier.get("species") or ""
    record = qc_mod.run_qc(app, path, species)   # always measured afresh: profiles and limits may have changed
    decision = gate_mod.run_gate(app, record)
    reply = gate_mod.brief(decision)
    override = app.store.latest_override(record["sha256"])
    if override:
        # A person has decided for this exact file. Report that as the decision, so that "annotate
        # only after proceed" stays the one rule to follow, and say what the gate itself found.
        who = override["who"] or "unknown"
        reply = {"status": "done", "decision": override["decision"], "decided_by": f"person:{who}",
                 "reason": f"A person ({who}) overruled the quality gate for this file: "
                           f"{override['reason'] or 'no reason given'}. The gate itself said "
                           f"'{decision['decision']}': {decision['reason']}",
                 "gate_decision": decision["decision"]}
    return app.with_hint(reply, gate_mod.NEXT_HINT[reply["decision"]])


def gate_status(app, path: Path) -> tuple[str, dict | None]:
    """(sha256, the decision that currently counts for this file or None)."""
    sha256 = file_sha256(path)
    session = app.session if app.cfg.get("server.require_session_gate", False) else None
    return sha256, app.store.effective_decision(sha256, session)


# -- annotate ------------------------------------------------------------------------
async def annotate(app, assembly: str, sample_id: str = "", genus: str = "", species: str = "",
                   wait_s: float | None = None) -> dict:
    path = input_file(assembly, _FASTA_SUFFIXES, "assembly FASTA")
    sha256, decision = gate_status(app, path)
    if decision is None:
        return app.with_hint({"status": "refused", "step": "annotate",
                              "reason": "No quality-gate decision is recorded for this assembly, so it cannot be annotated yet."},
                             "Call qc_gate with this assembly first.")
    if decision["decision"] != "proceed":
        return app.with_hint({"status": "refused", "step": "annotate", "gate_decision": decision["decision"],
                              "reason": f"The quality gate said '{decision['decision']}' for this assembly: "
                                        f"{decision.get('reason', '')} Annotation is blocked."},
                             "Do not retry annotate. Tell the user the gate decision and its reason. "
                             "Only a person can override it (asmgate override).")
    if sample_id:
        sample = clean_sample_id(sample_id)
    else:
        try:  # assemblies made here live in <runs>/<sample>/assembly-*/contigs.fa
            sample = clean_sample_id(path.relative_to(app.cfg.runs_dir).parts[0])
        except (ValueError, IndexError, UserError):
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.name.split(".")[0]).strip("_")[:40] or "sample"
            sample = clean_sample_id(f"{stem}-{sha256[:8]}")   # the file's own name, made unique
    if not genus and not species:
        known = (app.store.latest_qc(sha256) or {}).get("species") or ""
        parts = known.split()
        if len(parts) >= 2:
            genus, species = parts[0], " ".join(parts[1:])
    genus, species = " ".join(genus.split()), " ".join(species.split())
    if species and not genus and len(species.split()) >= 2:
        genus, species = species.split()[0], " ".join(species.split()[1:])
    elif genus and species.lower().startswith(genus.lower() + " "):
        species = species[len(genus) + 1:]
    for label, value in (("genus", genus), ("species", species)):
        if value and not re.fullmatch(r"[A-Za-z][A-Za-z0-9 ._-]{0,60}", value):
            raise UserError(f"{label} '{value}' contains characters Prokka cannot take.",
                            f"Pass a plain {label} name, e.g. genus=\"Staphylococcus\", species=\"aureus\".")
    outdir = app.cfg.runs_dir / sample / "annotation"
    outdir.parent.mkdir(parents=True, exist_ok=True)
    kingdom = str(app.cfg.get("annotate.kingdom", "Bacteria"))
    extra = [str(x) for x in (app.cfg.get("annotate.extra_args") or [])]
    version = app.tools.version("prokka")
    args = ["--outdir", str(outdir), "--prefix", sample, "--cpus", str(default_cpus(app.cfg)),
            "--kingdom", kingdom, "--force"]
    if genus:
        args += ["--genus", genus.replace(" ", "_")]
    if species:
        args += ["--species", species.replace(" ", "_")]
    long_names = assembly_stats(path)["max_id_length"] > 37
    if long_names:  # Prokka rejects contig names over 37 characters unless told to rename them
        args += ["--centre", "X", "--compliant"]
    args += [*extra, str(path)]
    cmd, env = app.tools.command("prokka", args, read_dirs=(path.parent,), write_dirs=(outdir.parent,))
    key = _key("annotate", version, sha256, genus, species, kingdom, extra, str(outdir))
    meta = {"sample_id": sample, "outdir": str(outdir), "prefix": sample, "tool": f"prokka {version}",
            "assembly": str(path), "renamed_contigs": long_names}
    return await _start_or_join(app, "annotate", key, cmd, env, meta, wait_s)


def parse_prokka_summary(text: str) -> dict:
    """Prokka's <prefix>.txt: 'key: value' lines with feature counts."""
    out: dict = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if key == "organism":
            out["organism"] = value
        elif value.isdigit():
            out[key] = int(value)
    return out


def _finalize_annotate(app, job: dict) -> dict:
    meta = job["meta"]
    outdir, prefix = Path(meta["outdir"]), meta["prefix"]
    summary_file, gff = outdir / f"{prefix}.txt", outdir / f"{prefix}.gff"
    if job["exit_code"] != 0 or not summary_file.is_file() or not gff.is_file():
        log_tail = tail_text(Path(job["log"]))
        lowered = log_tail.lower()
        fix = "Read the log for the cause."
        if "not been indexed" in lowered or "setupdb" in lowered:
            fix = "Prokka's databases are not set up. Run `prokka --setupdb` in the tools environment once."
        elif "tbl2asn" in lowered:
            fix = "Prokka's tbl2asn helper failed. Reinstall Prokka from bioconda (it brings tbl2asn-forever)."
        elif job["exit_code"] == 127 or "could not start" in lowered:
            fix = "Prokka could not be started. Run `asmgate doctor` to check the installation."
        return {"status": "failed", "step": "annotate", "sample_id": meta["sample_id"],
                "error": f"Prokka exited with code {job['exit_code']}.", "log_tail": log_tail,
                "log": job["log"], "fix": fix}
    summary = parse_prokka_summary(summary_file.read_text(errors="replace"))
    table = outdir / f"{prefix}.tsv"
    if table.is_file():
        cds = hypothetical = 0
        with open(table, newline="", errors="replace") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row.get("ftype") == "CDS":
                    cds += 1
                    hypothetical += (row.get("product") or "").strip().lower() == "hypothetical protein"
        if cds:
            summary["hypothetical_fraction"] = round(hypothetical / cds, 3)
    files = {ext: str(outdir / f"{prefix}.{ext}") for ext in ("gff", "gbk", "faa", "ffn", "tsv")
             if (outdir / f"{prefix}.{ext}").is_file()}
    result = {"status": "done", "sample_id": meta["sample_id"], "outdir": str(outdir), "summary": summary,
              "files": files, "seconds": job.get("seconds"), "tool": meta["tool"], "_must_exist": [str(gff)]}
    if meta.get("renamed_contigs"):
        result["note"] = "Contig names were longer than Prokka allows, so it renamed them (--compliant)."
    return result


# -- MLST ----------------------------------------------------------------------------
def mlst(app, assembly: str) -> dict:
    path = input_file(assembly, _FASTA_SUFFIXES, "assembly FASTA")
    result = _public(run_mlst(app, path))
    result.pop("scheme_genera", None)   # internal: used for the species cross-check
    return result


_FINALIZERS = {"assemble": _finalize_assemble, "annotate": _finalize_annotate}


def run_sync(coro):
    """Run one of the async steps from ordinary (non-async) code."""
    return asyncio.run(coro)
