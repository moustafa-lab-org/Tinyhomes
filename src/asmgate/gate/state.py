"""What a decision backend is shown: the QC record as text, and the question it answers."""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a quality gate in a bacterial genome pipeline. You are given quality-control findings "
    "for one genome assembly and decide whether it should go on to gene annotation. "
    "The words TYPICAL, UNUSUAL and EXTREME were computed by code from high-quality reference "
    "genomes of the same species; rely on them rather than judging the numbers yourself."
)
SYSTEM_PROMPT_RAW = (
    "You are a quality gate in a bacterial genome pipeline. You are given quality-control numbers "
    "for one genome assembly and decide whether it should go on to gene annotation."
)
QUESTION = "Should this assembly go on to gene annotation?"
STATEMENT = "This genome assembly is good enough to go on to gene annotation."
OPTIONS = {
    "proceed": "it looks like one reasonably complete genome of the stated species, so annotation will be trustworthy",
    "stop": "it looks contaminated, mixed, the wrong species, badly fragmented or incomplete, so annotation would mislead",
}
# Fixed instruction used both when fine-tuning Laya (laya-train --instructions) and at run time.
LAYA_INSTRUCTIONS = "Decide whether this bacterial genome assembly should proceed to gene annotation or stop."


def render_state(qc: dict, style: str = "worded") -> str:
    """The QC record as the text a decision backend reads.

    worded: comparisons with the species profile are already made and labelled.
    raw:    only the numbers and the species name (the control condition).
    """
    stats = qc["stats"]
    species = qc.get("species") or "unknown"
    source = {"user": "stated by the user", "mlst": "inferred from the MLST scheme",
              "none": "not known", "atb": "from AllTheBacteria"}.get(qc.get("species_source", "none"), "")
    lines = [f"Species: {species}" + (f" ({source})" if source and species != "unknown" else "")]
    if style == "raw":
        lines.append(f"Total length: {stats['total_length']:,} bp")
        lines.append(f"Contigs: {stats['contigs']:,}")
        lines.append(f"N50: {stats['n50']:,} bp")
        if stats.get("gc_percent") is not None:
            lines.append(f"GC content: {stats['gc_percent']:.1f}%")
        if stats.get("low_cov_fraction") is not None:
            lines.append(f"Share of assembly in low-coverage contigs: {100 * stats['low_cov_fraction']:.0f}%")
        depth = (qc.get("extras") or {}).get("est_depth")
        if depth is not None:
            lines.append(f"Estimated read depth: {depth}x")
        return "\n".join(lines)
    profile = qc.get("profile")
    if profile:
        lines.append(f"Reference: {profile['n_genomes']:,} high-quality AllTheBacteria genomes of this species.")
    lines.append("Findings:")
    lines.extend(f"- {finding['text']}" for finding in qc.get("findings", []))
    failures = qc.get("hard_failures") or []
    lines.append("Hard limits: all passed." if not failures else "Hard limits broken: " + "; ".join(failures) + ".")
    return "\n".join(lines)


def flagged(qc: dict) -> list[str]:
    """Short list of what stands out, for the human-readable reason."""
    return [f"{finding['metric'].replace('_', ' ')} {finding['flag']}"
            for finding in qc.get("findings", []) if finding["flag"] in {"unusual", "extreme"}]
