"""Species profiles: what a normal assembly of a species looks like.

A profile is a small table of quantiles (total length, contig count, N50, N90, GC) taken
from the high-quality genomes of one species in AllTheBacteria (ATB), exported once with
the `atb` command-line tool. The gate compares a new assembly with this table.
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import Config
from .tools import Tools, UserError

# profile metric -> ATB column
METRICS = {
    "total_length": "total_length",
    "contigs": "number",
    "n50": "N50",
    "n90": "N90",
    "gc_percent": "GC_Content",
    "completeness": "Completeness_General",
    "contamination": "Contamination",
}
QUANTILES = [0, 0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5, 100]

_ATB_FIX = ("Install the AllTheBacteria CLI with `./install.sh --with-atb` (run in the asmgate folder), "
            "then download its tables once with `atb fetch`.")


def slug(species: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", species.strip().lower()).strip("_")


def atb_version(tools: Tools, cfg: Config) -> str:
    exe = tools.find(str(cfg.get("tools.atb", "atb")))
    if exe is None:
        return "not installed"
    try:
        proc = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=30)
        match = re.search(r"\d+\.\d+\.\d+", proc.stdout + proc.stderr)
        return match.group(0) if match else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def atb_query(cfg: Config, tools: Tools, species: str, columns: list[str], *, hq_only: bool,
              limit: int | None = None, timeout_s: int = 3600) -> tuple[list[dict], str]:
    """Run `atb query` for one species and return (rows, message from atb)."""
    exe = tools.find(str(cfg.get("tools.atb", "atb")))
    if exe is None:
        raise UserError("The AllTheBacteria CLI ('atb') was not found.", _ATB_FIX)
    cmd = [exe, "query", "--species", species, "--columns", ",".join(columns), "--format", "tsv"]
    if hq_only:
        cmd.append("--hq-only")
    if limit:
        cmd += ["--limit", str(limit)]
    data_dir = str(cfg.get("tools.atb_data_dir") or "")
    if data_dir:
        cmd += ["--data-dir", str(Path(data_dir).expanduser())]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as err:
        raise UserError(f"atb query timed out after {timeout_s}s") from err
    message = " ".join(proc.stderr.split())[:400]
    if proc.returncode != 0:
        raise UserError(f"atb query failed: {message or 'no error text'}",
                        "If the tables are missing, run `atb fetch` (and set [tools] atb_data_dir "
                        "if they are not in the default place).")
    rows = list(csv.DictReader(io.StringIO(proc.stdout), delimiter="\t"))
    return rows, message


def _numbers(rows: list[dict], column: str) -> np.ndarray:
    values = []
    for row in rows:
        raw = (row.get(column) or "").strip()
        if not raw or raw.upper() in {"NA", "NAN", "NULL"}:
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return np.asarray(values, dtype=float)


def grid_step(values) -> float | None:
    """1.0 or 0.1 when every value sits on that grid (the data were rounded), else None."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    for step in (1.0, 0.1):
        if np.all(np.abs(arr / step - np.round(arr / step)) < 1e-6):
            return step
    return None


def resolution(profile: dict, metric: str) -> float | None:
    """How coarsely the reference values of `metric` were recorded (1.0, 0.1) or None if not rounded.

    AllTheBacteria takes GC from CheckM2, which reports two decimals of a fraction (0.33): whole
    percentages. A measured 32.8% then has to be compared as 33, or it falls outside a reference
    range that is 33 from end to end. Profiles built before this was recorded are recognised by
    their quantiles.
    """
    entry = profile.get("metrics", {}).get(metric)
    if not entry:
        return None
    if "resolution" in entry:
        return float(entry["resolution"]) if entry["resolution"] else None
    return grid_step(entry.get("q") or [])


def profile_from_rows(species: str, rows: list[dict], source: str) -> dict:
    """Turn ATB rows (already filtered to the high-quality set) into a profile."""
    metrics: dict[str, dict] = {}
    for metric, column in METRICS.items():
        values = _numbers(rows, column)
        if values.size == 0:
            continue
        if metric == "gc_percent" and float(np.nanmax(values)) <= 1.5:
            values = values * 100.0  # ATB stores GC as a fraction
        metrics[metric] = {"n": int(values.size),
                           "q": [round(float(v), 4) for v in np.percentile(values, QUANTILES)]}
        if metric == "gc_percent":
            metrics[metric]["resolution"] = grid_step(values)
    return {
        "species": species,
        "slug": slug(species),
        "source": source,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_genomes": len(rows),
        "quantiles": QUANTILES,
        "metrics": metrics,
    }


def build_profile(cfg: Config, tools: Tools, species: str) -> dict:
    columns = ["sample_accession", *METRICS.values()]
    rows, message = atb_query(cfg, tools, species, columns, hq_only=True)
    if not rows:
        raise UserError(f"AllTheBacteria returned no high-quality genomes for '{species}'. {message}".strip(),
                        "Check the spelling; ATB uses GTDB species names (try `atb query --species-like \"Genus%\"`).")
    profile = profile_from_rows(species, rows,
                                f"AllTheBacteria high-quality genomes via atb-cli {atb_version(tools, cfg)}")
    save_profile(cfg, profile)
    return profile


def save_profile(cfg: Config, profile: dict) -> Path:
    cfg.profiles_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.profiles_dir / f"{profile['slug']}.json"
    path.write_text(json.dumps(profile, indent=1))
    return path


def load_profile(cfg: Config, species: str | None) -> dict | None:
    """Profile for a species, or None when there is none or it rests on too few genomes."""
    if not species:
        return None
    path = cfg.profiles_dir / f"{slug(species)}.json"
    if not path.is_file():
        return None
    profile = json.loads(path.read_text())
    if int(profile.get("n_genomes", 0)) < int(cfg.get("qc.min_profile_genomes", 30)):
        return None
    return profile


def list_profiles(cfg: Config) -> list[dict]:
    out = []
    if cfg.profiles_dir.is_dir():
        for path in sorted(cfg.profiles_dir.glob("*.json")):
            try:
                profile = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            out.append({"species": profile.get("species"), "n_genomes": profile.get("n_genomes"),
                        "built": profile.get("built"), "file": str(path)})
    return out


def quantile(profile: dict, metric: str, pct: float) -> float | None:
    """Value of `metric` at percentile `pct` (must be one of the stored quantile points)."""
    entry = profile.get("metrics", {}).get(metric)
    if not entry:
        return None
    points = profile.get("quantiles", QUANTILES)
    return float(np.interp(pct, points, entry["q"]))


def percentile_of(profile: dict, metric: str, value: float) -> float | None:
    """Where `value` falls among the species' genomes, 0-100 (interpolated between quantiles)."""
    entry = profile.get("metrics", {}).get(metric)
    if not entry:
        return None
    points = profile.get("quantiles", QUANTILES)
    values = entry["q"]
    if value < values[0]:
        return 0.0
    if value > values[-1]:
        return 100.0
    equal = [p for p, v in zip(points, values, strict=True) if v == value]
    if equal:  # sits on a run of identical quantile values: use the middle of that run
        return (equal[0] + equal[-1]) / 2.0
    for index in range(1, len(values)):
        lo, hi = values[index - 1], values[index]
        if lo < value < hi:
            share = (value - lo) / (hi - lo)
            return points[index - 1] + share * (points[index] - points[index - 1])
    return None
