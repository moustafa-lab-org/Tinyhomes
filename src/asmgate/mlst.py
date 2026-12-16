"""MLST typing with tseemann/mlst, returned as a small structured record."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from .fasta import file_sha256
from .tools import UserError

# Scheme names that the scheme-to-species table leaves at genus level or that changed
# between mlst releases. ATB follows GTDB, where Shigella is part of Escherichia coli.
_SCHEME_ALIASES = {
    "ecoli": "Escherichia coli",
    "ecoli_achtman_4": "Escherichia coli",
    "salmonella": "Salmonella enterica",
    "senterica_achtman_2": "Salmonella enterica",
}
_ALLELE = re.compile(r"^([^()]+)\(([^()]*)\)$")


def parse_mlst_output(text: str) -> dict:
    """Parse one-sample mlst output, in either the `--full` or the classic layout."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("mlst produced no output")
    full = lines[0].upper().startswith("FILE\t")
    fields = lines[-1].split("\t")
    if len(fields) < 3 or (full and len(lines) < 2):
        raise ValueError(f"unexpected mlst output: {lines[-1][:200]}")
    scheme, st = fields[1].strip(), fields[2].strip()
    if full:
        status = fields[3].strip() if len(fields) > 3 else ""
        score: int | None = int(fields[4]) if len(fields) > 4 and fields[4].strip().isdigit() else None
        allele_fields = fields[5].split(";") if len(fields) > 5 and fields[5].strip() else []
    else:
        status, score, allele_fields = "", None, fields[3:]
    alleles: dict[str, str] = {}
    for item in allele_fields:
        match = _ALLELE.match(item.strip())
        if match:
            alleles[match.group(1)] = match.group(2)
    if not status:  # classic layout carries no status column: derive a plain-words one
        calls = list(alleles.values())
        if scheme == "-" or not alleles:
            status = "NONE"
        elif st.isdigit():
            status = "EXACT"
        elif any("," in call for call in calls):
            status = "MIXED"
        elif any(call in {"-", ""} or "?" in call for call in calls):
            status = "INCOMPLETE"
        else:
            status = "NOVEL"
    return {"scheme": None if scheme == "-" else scheme, "st": None if st == "-" else st,
            "status": status, "score": score, "alleles": alleles}


_ALIAS_GENERA = {
    "ecoli": {"Escherichia", "Shigella"},
    "ecoli_achtman_4": {"Escherichia", "Shigella"},
    "salmonella": {"Salmonella"},
    "senterica_achtman_2": {"Salmonella"},
}


def scheme_table(mlst_exe: str | None, scheme: str | None) -> tuple[set[str], set[str]]:
    """(species names, genus names) that mlst's scheme_species_map.tab lists for a scheme."""
    species_set: set[str] = set()
    genus_set: set[str] = set(_ALIAS_GENERA.get(scheme or "", set()))
    if not scheme or not mlst_exe:
        return species_set, genus_set
    table = Path(os.path.realpath(mlst_exe)).parent.parent / "db" / "scheme_species_map.tab"
    if not table.is_file():
        return species_set, genus_set
    for line in table.read_text(errors="replace").splitlines():
        if line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("\t")]
        if len(parts) >= 2 and parts[0] == scheme and parts[1]:
            genus_set.add(parts[1])
            if len(parts) >= 3 and parts[2]:
                species_set.add(f"{parts[1]} {parts[2]}")
    return species_set, genus_set


def scheme_species(mlst_exe: str | None, scheme: str | None) -> tuple[str | None, str | None]:
    """(species, genus) for an MLST scheme; each is None when the scheme does not pin it down."""
    if not scheme:
        return None, None
    if scheme in _SCHEME_ALIASES:
        species = _SCHEME_ALIASES[scheme]
        return species, species.split()[0]
    species_set, genus_set = scheme_table(mlst_exe, scheme)
    genus = next(iter(genus_set)) if len(genus_set) == 1 else None
    if len(species_set) == 1 and len(genus_set) == 1:
        return next(iter(species_set)), genus
    return None, genus


def run_mlst(app, assembly: Path, sha256: str | None = None) -> dict:
    """Type one assembly. The mlst call is cached on the file's SHA-256 and the mlst version."""
    assembly = Path(assembly)
    sha256 = sha256 or file_sha256(assembly)
    version = app.tools.version("mlst")
    key = f"mlst-call|{version}|{sha256}"
    parsed = app.store.cache_get(key)
    cached = parsed is not None
    if parsed is None:
        def call(extra: list[str]) -> subprocess.CompletedProcess:
            cmd, env = app.tools.command("mlst", [*extra, str(assembly)], read_dirs=(assembly.parent,))
            return subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                                  env={**os.environ, **env}, stdin=subprocess.DEVNULL)

        proc = call(["--full"])
        if proc.returncode != 0 and "full" in proc.stderr.lower() and "option" in proc.stderr.lower():
            proc = call([])  # mlst older than the --full option
        if proc.returncode != 0:
            tail = " ".join(proc.stderr.split())[-400:]
            raise UserError(f"mlst failed: {tail or 'no error text'}",
                            "Run `mlst --check` in the tools environment to see what is missing.")
        try:
            parsed = parse_mlst_output(proc.stdout)
        except ValueError as err:
            raise UserError(str(err)) from err
        app.store.cache_put(key, "mlst", parsed)
    exe = app.tools.find("mlst") if app.tools.runner == "native" else None
    species, genus = scheme_species(exe, parsed["scheme"])
    result = {"status": "done", **{"mlst_status" if k == "status" else k: v for k, v in parsed.items()},
              "species_guess": species, "genus_guess": genus,
              "scheme_genera": sorted(scheme_table(exe, parsed["scheme"])[1]), "tool": f"mlst {version}"}
    if cached:
        result["cached"] = True
    return result
