"""Assembly statistics straight from the FASTA file. No external tools."""
from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path
from typing import Iterator

_COV = re.compile(r"(?:\bcov=|_cov_)([0-9]+(?:\.[0-9]+)?)")


def open_text(path: str | Path):
    """Open a plain or gzip-compressed text file for reading."""
    path = Path(path)
    with open(path, "rb") as handle:
        magic = handle.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return open(path, "rt", encoding="ascii", errors="replace")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Yield (header without '>', sequence) for each record."""
    header: str | None = None
    parts: list[str] = []
    with open_text(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header = line[1:].strip()
                parts = []
            elif header is not None:
                parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts)


def _nx(lengths_desc: list[int], total: int, fraction: float) -> int:
    running = 0
    for length in lengths_desc:
        running += length
        if running >= total * fraction:
            return length
    return 0


def _weighted_median(pairs: list[tuple[float, int]]) -> float:
    pairs = sorted(pairs)
    total = sum(weight for _, weight in pairs)
    running = 0
    for value, weight in pairs:
        running += weight
        if running >= total / 2:
            return value
    return 0.0


def assembly_stats(path: str | Path) -> dict:
    """Contiguity, size, GC and (when contig headers carry it) coverage evenness.

    Coverage comes from Shovill ("cov=13.1") or SPAdes ("_cov_13.1") contig names. The
    low/high coverage fractions are the share of bases in contigs of at least 1 kb whose
    coverage is under half, or over twice, the length-weighted median.
    """
    lengths: list[int] = []
    gc = at = n_bases = 0
    cov_pairs: list[tuple[float, int]] = []
    cov_gc: list[tuple[float, int, int]] = []   # (coverage, G+C, A+T) per contig of 1 kb or more
    longest_id = 0
    for header, seq in read_fasta(path):
        if not seq:
            continue
        upper = seq.upper()
        length = len(upper)
        lengths.append(length)
        contig_gc = upper.count("G") + upper.count("C")
        contig_at = upper.count("A") + upper.count("T")
        gc += contig_gc
        at += contig_at
        n_bases += upper.count("N")
        longest_id = max(longest_id, len(header.split()[0]) if header else 0)
        match = _COV.search(header)
        if match and length >= 1000:
            cov_pairs.append((float(match.group(1)), length))
            cov_gc.append((float(match.group(1)), contig_gc, contig_at))
    total = sum(lengths)
    if not lengths:
        return {"total_length": 0, "contigs": 0, "n50": 0, "n90": 0, "longest": 0, "shortest": 0,
                "mean_length": 0, "gc_percent": None, "n_bases": 0, "contigs_ge_1kb": 0,
                "max_id_length": 0, "cov_median": None, "low_cov_fraction": None,
                "high_cov_fraction": None, "low_cov_bp": None, "low_cov_contigs": None,
                "low_cov_gc_percent": None}
    ordered = sorted(lengths, reverse=True)
    stats = {
        "total_length": total,
        "contigs": len(lengths),
        "n50": _nx(ordered, total, 0.5),
        "n90": _nx(ordered, total, 0.9),
        "longest": ordered[0],
        "shortest": ordered[-1],
        "mean_length": round(total / len(lengths), 1),
        "gc_percent": round(100.0 * gc / (gc + at), 2) if (gc + at) else None,
        "n_bases": n_bases,
        "contigs_ge_1kb": sum(1 for length in lengths if length >= 1000),
        "max_id_length": longest_id,
        "cov_median": None,
        "low_cov_fraction": None,
        "high_cov_fraction": None,
        "low_cov_bp": None,
        "low_cov_contigs": None,
        "low_cov_gc_percent": None,   # GC of the low-coverage contigs: a contaminant usually differs
    }
    covered = sum(weight for _, weight in cov_pairs)
    if cov_pairs and covered >= 0.5 * total:
        median = _weighted_median(cov_pairs)
        stats["cov_median"] = round(median, 2)
        if median > 0:
            low = sum(weight for value, weight in cov_pairs if value < 0.5 * median)
            high = sum(weight for value, weight in cov_pairs if value > 2.0 * median)
            stats["low_cov_fraction"] = round(low / covered, 4)
            stats["high_cov_fraction"] = round(high / covered, 4)
            stats["low_cov_bp"] = low
            stats["low_cov_contigs"] = sum(1 for value, _ in cov_pairs if value < 0.5 * median)
            low_gc = sum(g for value, g, _ in cov_gc if value < 0.5 * median)
            low_at = sum(a for value, _, a in cov_gc if value < 0.5 * median)
            if low_gc + low_at:
                stats["low_cov_gc_percent"] = round(100.0 * low_gc / (low_gc + low_at), 2)
    return stats


def fingerprint(path: str | Path) -> str:
    """Cheap identity for large inputs (reads): resolved path, size and modification time."""
    path = Path(path).resolve()
    info = path.stat()
    return f"{path}|{info.st_size}|{int(info.st_mtime)}"
