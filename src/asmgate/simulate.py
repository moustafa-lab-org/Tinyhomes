"""Make read sets with a known problem, so the gate can be tested where the cause is known.

  simulate_reads  idealised paired-end reads from any FASTA (e.g. an ATB assembly)
  downsample      keep a fraction of the read pairs (low coverage)
  mix             replace a fraction of the reads with reads from another organism

Pure Python, no external tools. Simulated reads are cleaner than real ones (even coverage,
simple substitution errors only), so treat results on them as an optimistic bound.
"""
from __future__ import annotations

import gzip
import random
from pathlib import Path

from .fasta import open_text, read_fasta
from .tools import UserError

_COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _open_out(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        return gzip.open(path, "wt", compresslevel=3, encoding="ascii")
    return open(path, "wt", encoding="ascii")


def _outputs(out_prefix: str) -> tuple[Path, Path]:
    prefix = Path(out_prefix).expanduser()
    return Path(f"{prefix}_R1.fastq.gz"), Path(f"{prefix}_R2.fastq.gz")


def _records(path: str | Path):
    """Yield FASTQ records as 4-line strings."""
    with open_text(path) as handle:
        while True:
            lines = [handle.readline() for _ in range(4)]
            if not lines[0]:
                return
            if not lines[3]:
                raise UserError(f"{path} ends in the middle of a FASTQ record.")
            yield "".join(lines)


def _paired(r1: str | Path, r2: str | Path):
    """Yield (record1, record2); fail clearly when the two files are not the same length."""
    second = _records(r2)
    for record1 in _records(r1):
        record2 = next(second, None)
        if record2 is None:
            raise UserError(f"{r2} has fewer reads than {r1}; the files are not a matching pair.")
        yield record1, record2
    if next(second, None) is not None:
        raise UserError(f"{r2} has more reads than {r1}; the files are not a matching pair.")


def count_pairs(path: str | Path) -> int:
    with open_text(path) as handle:
        return sum(1 for _ in handle) // 4


def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def simulate_reads(genome: str, out_prefix: str, depth: float = 40.0, read_len: int = 150,
                   insert_mean: int = 400, insert_sd: int = 40, error_rate: float = 0.002,
                   seed: int = 1, name: str = "sim") -> dict:
    """Write paired-end reads sampled evenly from every contig of `genome`."""
    rng = random.Random(seed)
    contigs = [seq.upper() for _, seq in read_fasta(genome) if len(seq) >= read_len]
    if not contigs:
        raise UserError(f"{genome} has no sequence of at least {read_len} bp.")
    total = sum(len(seq) for seq in contigs)
    pairs = int(depth * total / (2 * read_len))
    out1, out2 = _outputs(out_prefix)
    quality = "I" * read_len
    p_error = min(1.0, error_rate * read_len)
    bases = "ACGT"

    def with_error(read: str) -> str:
        if rng.random() < p_error:
            position = rng.randrange(len(read))
            read = read[:position] + rng.choice(bases.replace(read[position], "") or bases) + read[position + 1:]
        return read

    picks = rng.choices(range(len(contigs)), weights=[len(seq) for seq in contigs], k=pairs)
    with _open_out(out1) as handle1, _open_out(out2) as handle2:
        for index, contig_index in enumerate(picks):
            seq = contigs[contig_index]
            insert = min(len(seq), max(read_len, int(rng.gauss(insert_mean, insert_sd))))
            start = rng.randrange(len(seq) - insert + 1)
            fragment = seq[start:start + insert]
            if rng.random() < 0.5:
                fragment = revcomp(fragment)
            read1 = with_error(fragment[:read_len])
            read2 = with_error(revcomp(fragment[-read_len:]))
            handle1.write(f"@{name}_{index}/1\n{read1}\n+\n{quality}\n")
            handle2.write(f"@{name}_{index}/2\n{read2}\n+\n{quality}\n")
    return {"r1": str(out1), "r2": str(out2), "pairs": pairs, "depth": depth, "genome_length": total}


def downsample(r1: str, r2: str, out_prefix: str, fraction: float, seed: int = 1) -> dict:
    """Keep each read pair with probability `fraction`."""
    if not 0 < fraction <= 1:
        raise UserError("fraction must be above 0 and at most 1.")
    rng = random.Random(seed)
    out1, out2 = _outputs(out_prefix)
    seen = kept = 0
    with _open_out(out1) as handle1, _open_out(out2) as handle2:
        for record1, record2 in _paired(r1, r2):
            seen += 1
            if rng.random() < fraction:
                kept += 1
                handle1.write(record1)
                handle2.write(record2)
    return {"r1": str(out1), "r2": str(out2), "pairs_in": seen, "pairs_out": kept, "fraction": fraction}


def mix(r1: str, r2: str, contaminant_r1: str, contaminant_r2: str, out_prefix: str,
        fraction: float, seed: int = 1) -> dict:
    """Read set of about the original size in which `fraction` of the pairs come from the contaminant."""
    if not 0 < fraction < 1:
        raise UserError("fraction must be between 0 and 1.")
    rng = random.Random(seed)
    main_pairs, other_pairs = count_pairs(r1), count_pairs(contaminant_r1)
    if main_pairs == 0 or other_pairs == 0:
        raise UserError("One of the read files is empty.")
    wanted_other = fraction * main_pairs
    p_other = min(1.0, wanted_other / other_pairs)
    out1, out2 = _outputs(out_prefix)
    kept_main = kept_other = 0
    with _open_out(out1) as handle1, _open_out(out2) as handle2:
        for record1, record2 in _paired(r1, r2):
            if rng.random() < 1.0 - fraction:
                kept_main += 1
                handle1.write(record1)
                handle2.write(record2)
        for record1, record2 in _paired(contaminant_r1, contaminant_r2):
            if rng.random() < p_other:
                kept_other += 1
                handle1.write(record1)
                handle2.write(record2)
    total = kept_main + kept_other
    return {"r1": str(out1), "r2": str(out2), "pairs_main": kept_main, "pairs_contaminant": kept_other,
            "achieved_fraction": round(kept_other / total, 4) if total else 0.0,
            "note": "" if p_other < 1.0 else "the contaminant read set was too small to reach the requested fraction"}
