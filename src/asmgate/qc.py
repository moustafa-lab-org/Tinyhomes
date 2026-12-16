"""Assembly QC: measure the assembly, compare it with its species profile, say what stands out.

All number comparisons happen here, in code. The decision model later sees the worded
findings (TYPICAL / UNUSUAL / EXTREME), not bare numbers it would have to compare itself.
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
from pathlib import Path

from . import profiles
from .fasta import assembly_stats, file_sha256
from .gate import rules as gate_rules
from .gate.rules import fmt_bp
from .mlst import run_mlst
from .tools import UserError, default_cpus


# -- extra evidence ------------------------------------------------------------------
def shovill_log_info(assembly: Path) -> dict:
    """Read depth, and the genome size Shovill estimated from the reads, from the log beside the assembly.

    The size is reported only when Shovill estimated it itself (from k-mer counts). When it
    was handed a size with --gsize, the number says nothing about the reads.
    """
    log = assembly.parent / "shovill.log"
    info: dict = {}
    if not log.is_file():
        return info
    estimated = False
    size = None
    try:
        with open(log, "rt", errors="replace") as handle:
            for line in handle:
                if "Estimating genome size" in line:
                    estimated = True
                elif "Using genome size" in line:
                    match = re.search(r"Using genome size (\d+)", line)
                    if match:
                        size = int(match.group(1))
                elif "Estimated sequencing depth" in line:
                    match = re.search(r"depth: (\d+)", line)
                    if match:
                        info["est_depth"] = int(match.group(1))
                    break
    except OSError:
        pass
    if estimated and size:
        info["est_genome_size"] = size
    return info


def run_checkm2(app, assembly: Path, sha256: str) -> dict:
    """Optional: CheckM2 completeness and contamination (slow; needs its database)."""
    key = f"checkm2|{app.tools.version('checkm2')}|{sha256}"
    cached = app.store.cache_get(key)
    if cached:
        return cached
    exe = app.tools.find("checkm2")
    if exe is None:
        raise UserError("qc.checkm2 is 'on' but the checkm2 program was not found.",
                        "Install CheckM2 (conda install -c bioconda checkm2; checkm2 database --download) "
                        "or set qc.checkm2 = \"off\".")
    outdir = app.cfg.home / "checkm2" / sha256[:16]
    cmd = [exe, "predict", "--input", str(assembly), "--output-directory", str(outdir),
           "--threads", str(default_cpus(app.cfg)), "--force"]
    database = str(app.cfg.get("qc.checkm2_db") or "")
    if database:
        cmd += ["--database_path", str(Path(database).expanduser())]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, stdin=subprocess.DEVNULL,
                          env={**os.environ, "PATH": app.tools.command("checkm2", [])[1]["PATH"]})
    report = outdir / "quality_report.tsv"
    if proc.returncode != 0 or not report.is_file():
        tail = " ".join((proc.stderr or proc.stdout).split())[-400:]
        raise UserError(f"CheckM2 failed: {tail or 'no quality_report.tsv was written'}")
    with open(report, newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise UserError("CheckM2 wrote an empty quality report.")
    result = {"completeness": float(rows[0]["Completeness"]), "contamination": float(rows[0]["Contamination"])}
    app.store.cache_put(key, "checkm2", result)
    return result


def genus_mismatch(stated_species: str, typed: dict) -> dict | None:
    """A confident MLST match to a scheme of another genus than the stated species, if there is one."""
    genera = set(typed.get("scheme_genera") or [])
    if not genera or typed.get("mlst_status") not in {"PERFECT", "NOVEL", "OK", "EXACT"}:
        return None
    stated_genus = re.sub(r"_[A-Z]+$", "", stated_species.split()[0])   # GTDB writes e.g. Enterococcus_B
    if stated_genus.lower() in {genus.lower() for genus in genera}:
        return None
    return {"scheme": typed.get("scheme"), "scheme_genera": sorted(genera), "st": typed.get("st")}


# -- comparison with the species profile -----------------------------------------------
def _band_two_sided(pct: float | None, low: float, high: float) -> tuple[str | None, str | None]:
    if pct is None:
        return None, None
    if low <= pct <= high:
        return "typical", None
    side = "low" if pct < low else "high"
    return ("extreme" if (pct <= 0.5 or pct >= 99.5) else "unusual"), side


def compare(stats: dict, profile: dict | None, rules: dict) -> dict:
    """Place each metric within the species' high-quality genomes."""
    if not profile:
        return {}
    out: dict[str, dict] = {}
    for metric in ("total_length", "contigs", "n50", "gc_percent"):
        value = stats.get(metric)
        median = profiles.quantile(profile, metric, 50)
        if value is None or median is None:
            continue
        # Reference values that were rounded (GC in AllTheBacteria is a whole percentage) are compared
        # at that same rounding; the difference from the median still uses the measured value.
        step = profiles.resolution(profile, metric) if metric == "gc_percent" else None
        compared = round(float(value) / step) * step if step else float(value)
        pct = profiles.percentile_of(profile, metric, compared)
        entry: dict = {"value": value, "median": round(median, 2),
                       "percentile": None if pct is None else round(pct, 1)}
        if metric == "gc_percent":
            entry["diff"] = round(float(value) - median, 2)
            if step:
                entry["resolution"] = step
                entry["compared_as"] = round(compared, 4)
            entry["band"], entry["side"] = _band_two_sided(pct, *rules["clear_gc_pct"])
        elif metric == "total_length":
            entry["ratio"] = round(float(value) / median, 3) if median else None
            entry["band"], entry["side"] = _band_two_sided(pct, *rules["clear_length_pct"])
        elif metric == "contigs":
            entry["ratio"] = round(float(value) / median, 3) if median else None
            if pct is not None:
                limit = rules["clear_contigs_max_pct"]
                entry["band"] = "typical" if pct <= limit else ("extreme" if pct >= 99.5 else "unusual")
                entry["side"] = None if pct <= limit else "high"
        else:  # n50: only low values are a concern
            entry["ratio"] = round(float(value) / median, 3) if median else None
            if pct is not None:
                limit = rules["clear_n50_min_pct"]
                entry["band"] = "typical" if pct >= limit else ("extreme" if pct <= 0.5 else "unusual")
                entry["side"] = None if pct >= limit else "low"
        out[metric] = entry
    return out


def _tail_words(pct: float, side: str) -> str:
    """'larger than 99% of reference genomes' style wording for a percentile."""
    if side == "high":
        share = min(pct, 99.9)
        return f"than {share:.3g}% of reference genomes"
    share = min(100.0 - pct, 99.9)
    return f"than {share:.3g}% of reference genomes"


def make_findings(stats: dict, comparisons: dict, extras: dict, rules: dict, profile: dict | None) -> list[dict]:
    """Worded findings. Each has a flag: typical | unusual | extreme | info."""
    out: list[dict] = []

    def add(metric: str, flag: str, text: str) -> None:
        out.append({"metric": metric, "flag": flag, "text": text})

    length, contigs, n50, gc = stats["total_length"], stats["contigs"], stats["n50"], stats.get("gc_percent")
    cmp = comparisons.get("total_length")
    if cmp and cmp.get("band"):
        base = f"Total length {fmt_bp(length)} is {cmp['ratio']:.2f}x the species median ({fmt_bp(cmp['median'])})"
        if cmp["band"] == "typical":
            add("total_length", "typical", f"{base}: TYPICAL.")
        else:
            word = "larger" if cmp["side"] == "high" else "smaller"
            add("total_length", cmp["band"], f"{base}: {cmp['band'].upper()}, {word} "
                f"{_tail_words(cmp['percentile'], cmp['side'])}.")
    else:
        add("total_length", "info", f"Total length {fmt_bp(length)} ({length:,} bp).")

    cmp = comparisons.get("contigs")
    if cmp and cmp.get("band"):
        base = f"{contigs:,} contigs (species median {cmp['median']:.0f})"
        if cmp["band"] == "typical":
            add("contigs", "typical", f"{base}: TYPICAL.")
        else:
            add("contigs", cmp["band"], f"{base}: {cmp['band'].upper()}, more fragmented "
                f"{_tail_words(cmp['percentile'], 'high')}.")
    else:
        add("contigs", "info", f"{contigs:,} contigs.")

    cmp = comparisons.get("n50")
    if cmp and cmp.get("band"):
        base = f"N50 {fmt_bp(n50)} (species median {fmt_bp(cmp['median'])})"
        if cmp["band"] == "typical":
            add("n50", "typical", f"{base}: TYPICAL.")
        else:
            add("n50", cmp["band"], f"{base}: {cmp['band'].upper()}, lower {_tail_words(cmp['percentile'], 'low')}.")
    else:
        add("n50", "info", f"N50 {fmt_bp(n50)} ({n50:,} bp).")

    if gc is not None:
        cmp = comparisons.get("gc_percent")
        if cmp and cmp.get("band"):
            median_text = f"{cmp['median']:.1f}%"
            if (cmp.get("resolution") or 0) >= 1:
                median_text = f"{cmp['median']:.0f}%, reference values are whole percentages"
            if cmp["band"] == "typical":
                add("gc_percent", "typical", f"GC content {gc:.1f}% (species median {median_text}): TYPICAL.")
            else:
                direction = "above" if cmp["diff"] > 0 else "below"
                add("gc_percent", cmp["band"], f"GC content {gc:.1f}% is {abs(cmp['diff']):.1f} points {direction} "
                    f"the species median ({median_text}): {cmp['band'].upper()}.")
        else:
            add("gc_percent", "info", f"GC content {gc:.1f}%.")

    low_cov = stats.get("low_cov_fraction")
    if low_cov is not None:
        if low_cov > rules["clear_max_low_cov_fraction"]:
            share = f"{100 * low_cov:.0f}%" if low_cov >= 0.095 else f"{100 * low_cov:.1f}%"
            text = (f"{share} of the assembly ({stats.get('low_cov_contigs') or 0} contigs, "
                    f"{fmt_bp(stats.get('low_cov_bp') or 0)}) has less than half the typical read coverage")
            low_gc = stats.get("low_cov_gc_percent")
            if low_gc is not None and gc is not None and abs(low_gc - gc) >= 2.0:
                text += f", and those contigs have {low_gc:.1f}% GC against {gc:.1f}% overall"
            add("coverage", "unusual", text + ": UNUSUAL, a sign of a second organism in the sample.")
        else:
            add("coverage", "typical", "Read coverage is even across contigs: TYPICAL.")

    ratio = gate_rules.size_vs_reads_outlier(stats, extras, rules)
    if ratio is not None:
        add("size_vs_reads", "unusual", f"Assembly length is {ratio:.2f}x the genome size estimated from the "
            "reads: UNUSUAL, a sign of extra or missing sequence.")
    depth = extras.get("est_depth")
    if depth is not None:
        if depth < 20:
            add("depth", "unusual", f"Estimated read depth {depth}x: LOW (under 20x).")
        else:
            add("depth", "info", f"Estimated read depth {depth}x.")

    mismatch = extras.get("mlst_genus_mismatch")
    if mismatch:
        add("species_check", "extreme", f"MLST matched the {mismatch['scheme']} scheme "
            f"({' / '.join(mismatch['scheme_genera'])}), a different genus from the stated species: EXTREME, "
            "a sign of a sample mix-up or the wrong species.")
    checkm2 = extras.get("checkm2")
    if checkm2:
        add("checkm2", "info", f"CheckM2: completeness {checkm2['completeness']:.1f}%, "
            f"contamination {checkm2['contamination']:.1f}%.")
    if not profile:
        add("profile", "info", "No species reference profile is available, so only general limits were checked.")
    return out


# -- the QC step ---------------------------------------------------------------------
def run_qc(app, assembly: Path, species: str = "") -> dict:
    """Compute, store and return the full QC record for one assembly file."""
    assembly = Path(assembly)
    sha256 = file_sha256(assembly)
    stats = assembly_stats(assembly)
    extras: dict = shovill_log_info(assembly)

    species = " ".join(species.split())
    species_source = "user" if species else "none"
    if stats["contigs"] and app.cfg.get("qc.infer_species_with_mlst", True) and app.tools.available("mlst"):
        try:
            typed = run_mlst(app, assembly, sha256)
        except (UserError, subprocess.SubprocessError, OSError):
            typed = {}  # species stays as given (or unknown: the gate then has no profile to lean on)
        if not species and typed.get("species_guess"):
            species, species_source = typed["species_guess"], "mlst"
        elif species:
            mismatch = genus_mismatch(species, typed)
            if mismatch:
                extras["mlst_genus_mismatch"] = mismatch

    if str(app.cfg.get("qc.checkm2", "off")).lower() == "on" and stats["contigs"]:
        extras["checkm2"] = run_checkm2(app, assembly, sha256)

    record = record_from_stats(app.cfg, stats, species, species_source, extras=extras,
                               assembly=str(assembly), sha256=sha256)
    app.store.record_qc(sha256, str(assembly), species or None, record)
    return record


def record_from_stats(cfg, stats: dict, species: str | None, species_source: str, *, extras: dict | None = None,
                      assembly: str = "", sha256: str = "", profile: dict | None = None) -> dict:
    """Build the QC record from measured statistics (also used for ATB rows in the benchmark)."""
    rules = cfg.get("gate.rules")
    extras = extras or {}
    profile = profile if profile is not None else profiles.load_profile(cfg, species)
    comparisons = compare(stats, profile, rules)
    record = {
        "assembly": assembly,
        "assembly_id": sha256[:12] if sha256 else "",
        "sha256": sha256,
        "species": species or None,
        "species_source": species_source,
        "stats": stats,
        "extras": extras,
        "profile": None if not profile else {"species": profile["species"], "n_genomes": profile["n_genomes"],
                                             "built": profile.get("built"), "source": profile.get("source")},
        "comparisons": comparisons,
        "findings": make_findings(stats, comparisons, extras, rules, profile) if stats.get("contigs") else [],
        "hard_failures": gate_rules.hard_failures(stats, comparisons, extras.get("checkm2"), rules),
    }
    record["not_clear"] = gate_rules.not_clear_reasons(stats, comparisons, rules, profile is not None, extras)
    return record


def brief(record: dict) -> dict:
    """The compact view of a QC record that goes back to the model."""
    stats = record["stats"]
    keep = ("total_length", "contigs", "n50", "gc_percent")
    out = {
        "status": "done",
        "assembly_id": record["assembly_id"],
        "species": record["species"],
        "species_source": record["species_source"],
        "reference_genomes": record["profile"]["n_genomes"] if record["profile"] else 0,
        "stats": {key: stats[key] for key in keep},
        "findings": [finding["text"] for finding in record["findings"]],
        "hard_limits": "all passed" if not record["hard_failures"] else record["hard_failures"],
    }
    return out
