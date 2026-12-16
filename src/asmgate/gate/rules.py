"""The part of the gate that is plain code: hard limits and the 'clearly fine' band.

Hard limits follow AllTheBacteria's high-quality criteria (length 100 kb-15 Mb, at most
2,000 contigs, N50 at least 2,000; completeness >= 90% and contamination <= 5% when
CheckM2 was run), plus two checks against the species profile. Thresholds live in
[gate.rules] in the config.
"""
from __future__ import annotations


def fmt_bp(value: float) -> str:
    value = float(value)
    if value >= 1e6:
        return f"{value / 1e6:.2f} Mb"
    if value >= 1e3:
        return f"{value / 1e3:.0f} kb"
    return f"{value:.0f} bp"


def hard_failures(stats: dict, comparisons: dict, checkm2: dict | None, rules: dict) -> list[str]:
    """Reasons this assembly must not be annotated. Empty list = no hard limit broken."""
    if not stats.get("contigs"):
        return ["the assembly file contains no sequences"]
    out: list[str] = []
    length, contigs, n50 = stats["total_length"], stats["contigs"], stats["n50"]
    if length < rules["min_length"]:
        out.append(f"total length {fmt_bp(length)} is under the {fmt_bp(rules['min_length'])} minimum")
    if length > rules["max_length"]:
        out.append(f"total length {fmt_bp(length)} is over the {fmt_bp(rules['max_length'])} maximum")
    if contigs > rules["max_contigs"]:
        out.append(f"{contigs:,} contigs is over the limit of {rules['max_contigs']:,}")
    if n50 < rules["min_n50"]:
        out.append(f"N50 {fmt_bp(n50)} is under the {fmt_bp(rules['min_n50'])} minimum")
    if checkm2:
        completeness, contamination = checkm2.get("completeness"), checkm2.get("contamination")
        if completeness is not None and completeness < rules["min_completeness"]:
            out.append(f"CheckM2 completeness {completeness:.1f}% is under {rules['min_completeness']:.0f}%")
        if contamination is not None and contamination > rules["max_contamination"]:
            out.append(f"CheckM2 contamination {contamination:.1f}% is over {rules['max_contamination']:.0f}%")
    length_cmp = comparisons.get("total_length")
    if length_cmp and length_cmp.get("ratio") is not None:
        low, high = rules["length_ratio_stop"]
        if not (low <= length_cmp["ratio"] <= high):
            out.append(f"total length is {length_cmp['ratio']:.2f}x the species median "
                       f"(allowed {low:g}x to {high:g}x)")
    gc_cmp = comparisons.get("gc_percent")
    if gc_cmp and gc_cmp.get("diff") is not None and abs(gc_cmp["diff"]) > rules["gc_diff_stop"]:
        out.append(f"GC content {gc_cmp['value']:.1f}% is {abs(gc_cmp['diff']):.1f} points from the "
                   f"species median of {gc_cmp['median']:.1f}%")
    return out


def size_vs_reads_outlier(stats: dict, extras: dict, rules: dict) -> float | None:
    """Assembly length / genome size Shovill estimated from the reads, when far outside the band.

    That estimate is rough (it undershoots below about 40x depth), so the band is wide and
    the check is only made at 30x or more. Returns None when there is nothing to flag.
    """
    est_size, depth = extras.get("est_genome_size"), extras.get("est_depth")
    if not est_size or depth is None or depth < 30:
        return None
    ratio = stats["total_length"] / est_size
    low, high = rules["size_vs_reads_ratio"]
    return None if low <= ratio <= high else ratio


def not_clear_reasons(stats: dict, comparisons: dict, rules: dict, has_profile: bool,
                      extras: dict | None = None) -> list[str]:
    """Why this assembly is not an obvious pass. Empty list = clear pass."""
    out: list[str] = []
    mismatch = (extras or {}).get("mlst_genus_mismatch")
    if mismatch:
        out.append(f"MLST matched a scheme of another genus ({' / '.join(mismatch['scheme_genera'])})")
    ratio = size_vs_reads_outlier(stats, extras or {}, rules)
    if ratio is not None:
        out.append(f"assembly length is {ratio:.2f}x the genome size estimated from the reads")
    if not has_profile:
        return [*out, "no species reference profile to compare against"]
    labels = {"total_length": "total length", "contigs": "contig count", "n50": "N50", "gc_percent": "GC content"}
    for metric in ("total_length", "contigs", "n50"):
        if metric not in comparisons:
            out.append(f"the species profile has no {labels[metric]} data")
    for metric, label in labels.items():
        cmp = comparisons.get(metric)
        if cmp and cmp.get("band") != "typical":
            out.append(f"{label} is {cmp.get('band')} for the species")
    low_cov = stats.get("low_cov_fraction")
    if low_cov is not None and low_cov > rules["clear_max_low_cov_fraction"]:
        out.append(f"{100 * low_cov:.1f}% of the assembly has less than half the typical coverage")
    return out
