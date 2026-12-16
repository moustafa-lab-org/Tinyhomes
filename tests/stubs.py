"""Stand-in programs for the test suite: shovill, prokka, mlst and atb.

Each is a tiny Python script that accepts the same arguments as the real program and
writes output files of the same shape. Behaviour is steered with environment variables:
  STUB_DELAY          seconds to sleep before finishing (shovill, prokka)
  STUB_SHOVILL_FAIL   make shovill fail
  STUB_SHOVILL_LOWDEPTH  make shovill fail the way it does on very low read depth, unless --gsize is given
  STUB_PROKKA_FAIL    make prokka fail the way an unindexed install does
  STUB_MLST_OLD       make mlst reject --full, like releases before that option
  STUB_ATB_TABLE      TSV file the fake `atb query` reads its rows from
"""
from __future__ import annotations

import stat
import sys
from pathlib import Path

_SHOVILL = r'''
import os, shutil, sys, time
args = sys.argv[1:]
if "--version" in args:
    print("shovill 9.9.9"); sys.exit(0)
if "--check" in args:
    sys.exit(0)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
time.sleep(float(os.environ.get("STUB_DELAY", "0")))
if os.environ.get("STUB_SHOVILL_FAIL"):
    print("[shovill] ERROR: SPAdes ran out of memory"); sys.exit(1)
if os.environ.get("STUB_SHOVILL_LOWDEPTH") and "--gsize" not in args:
    print("[shovill] Using genome size 16398 bp")
    print("[spades] == Error ==  system call for spades-core finished abnormally"); sys.exit(2)
out, r1 = opt("--outdir"), opt("--R1")
os.makedirs(out, exist_ok=True)
shutil.copyfile(r1 + ".assembly.fa", os.path.join(out, "contigs.fa"))
with open(os.path.join(out, "shovill.log"), "w") as log:
    if "--gsize" not in args:
        log.write("[shovill] Estimating genome size by counting unqiue 21-mers > frequency 10 \n")
    log.write("[shovill] Using genome size " + (opt("--gsize") or "2760435") + " bp\n")
    log.write("[shovill] Estimated sequencing depth: 51 x\n")
print("[shovill] assembler=" + str(opt("--assembler")) + " Done.")
'''

_PROKKA = r'''
import os, sys, time
args = sys.argv[1:]
if "--version" in args:
    sys.stderr.write("prokka 9.9.9\n"); sys.exit(0)
if "--listdb" in args:
    print("[00:00:00] * Kingdoms: Bacteria"); sys.exit(0)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
time.sleep(float(os.environ.get("STUB_DELAY", "0")))
if os.environ.get("STUB_PROKKA_FAIL"):
    print("[00:00:00] The sequence databases have not been indexed. Please run 'prokka --setupdb' first."); sys.exit(2)
out, prefix, source = opt("--outdir"), opt("--prefix"), args[-1]
contigs = bases = 0
for line in open(source):
    if line.startswith(">"):
        contigs += 1
    else:
        bases += len(line.strip())
os.makedirs(out, exist_ok=True)
base = os.path.join(out, prefix)
organism = " ".join(x for x in (opt("--genus"), opt("--species")) if x) or "Genus species"
open(base + ".txt", "w").write(f"organism: {organism} strain \ncontigs: {contigs}\nbases: {bases}\nCDS: 2619\ntRNA: 62\ntmRNA: 1\n")
open(base + ".gff", "w").write("##gff-version 3\n")
open(base + ".tsv", "w").write("locus_tag\tftype\tlength_bp\tgene\tEC_number\tCOG\tproduct\n"
    "X_1\tCDS\t939\tmntA\t\t\tManganese-binding lipoprotein MntA\n"
    "X_2\tCDS\t645\t\t\t\thypothetical protein\n"
    "X_3\tCDS\t300\t\t\t\thypothetical protein\n"
    "X_4\tCDS\t744\tmntB\t\t\tManganese transport system protein\n"
    "X_5\ttRNA\t75\t\t\t\ttRNA-Ala\n")
for ext in ("gbk", "faa", "ffn"):
    open(base + "." + ext, "w").write("stub\n")
print("[00:00:00] Annotation finished successfully.")
'''

_MLST = r'''
import os, sys
args = sys.argv[1:]
if "--version" in args:
    print("mlst 9.9.9"); sys.exit(0)
if "--check" in args:
    sys.exit(0)
if "--full" in args and os.environ.get("STUB_MLST_OLD"):
    sys.stderr.write("Unknown option: full\n"); sys.exit(2)
source = args[-1]
if "--full" in args:
    print("FILE\tSCHEME\tST\tSTATUS\tSCORE\tALLELES")
    print(source + "\tsaureus\t8\tPERFECT\t100\tarcC(3);aroE(3);glpF(1);gmk(1);pta(4);tpi(4);yqiL(3)")
else:
    print(source + "\tsaureus\t8\tarcC(3)\taroE(3)\tglpF(1)\tgmk(1)\tpta(4)\ttpi(4)\tyqiL(3)")
'''

_ATB = r'''
import csv, os, sys
args = sys.argv[1:]
if not args or args[0] == "version":
    print("atb-cli version: 9.9.9"); sys.exit(0)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
if args[0] != "query":
    sys.stderr.write("unsupported in the stub\n"); sys.exit(1)
table = os.environ.get("STUB_ATB_TABLE")
if not table or not os.path.exists(table):
    sys.stderr.write("Error: index not found. Run: atb fetch\n"); sys.exit(1)
species, columns = opt("--species"), opt("--columns").split(",")
rows = [r for r in csv.DictReader(open(table), delimiter="\t") if r["sylph_species"].lower() == species.lower()]
if "--hq-only" in args:
    rows = [r for r in rows if r["hq_filter"] == "PASS"]
if opt("--limit"):
    rows = rows[:int(opt("--limit"))]
if not rows:
    sys.stderr.write('No results for species "%s"\n' % species)
sys.stderr.write("%d result(s)\n" % len(rows))
print("\t".join(columns))
for r in rows:
    print("\t".join(r.get(c, "") for c in columns))
'''


def install(root: Path) -> Path:
    """Write the stand-ins into <root>/bin (and mlst's species table into <root>/db)."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, body in (("shovill", _SHOVILL), ("prokka", _PROKKA), ("mlst", _MLST), ("atb", _ATB)):
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (root / "db").mkdir(exist_ok=True)
    (root / "db" / "scheme_species_map.tab").write_text(
        "#SCHEME\tGENUS\tSPECIES\nsaureus\tStaphylococcus\taureus\nklebsiella\tKlebsiella\tpneumoniae\n"
        "klebsiella\tKlebsiella\toxytoca\nachromobacter\tAchromobacter\t\n")
    return root


def write_atb_table(path: Path, rows: list[dict]) -> Path:
    columns = ["sample_accession", "sylph_species", "hq_filter", "total_length", "number", "N50", "N90",
               "GC_Content", "Completeness_General", "Contamination", "mlst_status"]
    with open(path, "w") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(column, "")) for column in columns) + "\n")
    return path
