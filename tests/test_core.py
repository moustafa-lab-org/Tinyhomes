"""Assembly statistics, species profiles, MLST parsing, calibration, read simulation."""
from __future__ import annotations

import gzip
import json
import math

import pytest
from conftest import FIXTURE_PROFILE, typical_lengths, write_assembly

from asmgate import profiles, simulate
from asmgate.fasta import assembly_stats, file_sha256
from asmgate.gate import calibration
from asmgate.mlst import parse_mlst_output, scheme_species
from asmgate.tools import UserError


# -- FASTA statistics ----------------------------------------------------------------
def test_assembly_stats_known_values(tmp_path):
    path = write_assembly(tmp_path / "a.fa", [5000, 3000, 2000])
    stats = assembly_stats(path)
    assert stats["total_length"] == 10000
    assert stats["contigs"] == 3
    assert stats["n50"] == 5000          # 5000 alone reaches half of 10000
    assert stats["n90"] == 2000
    assert stats["longest"] == 5000 and stats["shortest"] == 2000
    assert 30 < stats["gc_percent"] < 36
    assert stats["cov_median"] == 50.0 and stats["low_cov_fraction"] == 0.0


def test_n50_definition(tmp_path):
    path = write_assembly(tmp_path / "a.fa", [4000, 3000, 2000, 1000])
    assert assembly_stats(path)["n50"] == 3000  # 4000 < 5000 <= 4000 + 3000


def test_gzip_and_empty(tmp_path):
    plain = write_assembly(tmp_path / "a.fa", [3000, 1000])
    zipped = tmp_path / "a.fa.gz"
    zipped.write_bytes(gzip.compress(plain.read_bytes()))
    assert assembly_stats(zipped)["total_length"] == 4000
    empty = tmp_path / "empty.fa"
    empty.write_text("")
    assert assembly_stats(empty)["contigs"] == 0


def test_low_coverage_fraction(tmp_path):
    # 8 kb at 50x and 2 kb at 5x: the low-coverage contig is 20% of the assembly
    path = write_assembly(tmp_path / "mix.fa", [4000, 4000, 2000], coverages=[50, 52, 5])
    stats = assembly_stats(path)
    assert stats["low_cov_fraction"] == pytest.approx(0.2)
    assert stats["high_cov_fraction"] == 0.0
    assert stats["low_cov_bp"] == 2000 and stats["low_cov_contigs"] == 1
    assert 28 < stats["low_cov_gc_percent"] < 38


def test_spades_style_names_and_no_coverage(tmp_path):
    path = tmp_path / "s.fa"
    path.write_text(">NODE_1_length_3000_cov_13.5\n" + "A" * 3000 + "\n>NODE_2_length_1000_cov_3.0\n" + "C" * 1000 + "\n")
    assert assembly_stats(path)["low_cov_fraction"] == pytest.approx(0.25)
    bare = tmp_path / "b.fa"
    bare.write_text(">chr1\n" + "ACGT" * 500 + "\n")
    assert assembly_stats(bare)["low_cov_fraction"] is None


def test_sha_changes_with_content(tmp_path):
    path = write_assembly(tmp_path / "a.fa", [2000])
    before = file_sha256(path)
    path.write_text(path.read_text() + ">extra\nACGT\n")
    assert file_sha256(path) != before


# -- profiles ------------------------------------------------------------------------
def test_percentile_interpolation_and_edges():
    profile = FIXTURE_PROFILE
    assert profiles.percentile_of(profile, "total_length", 2.80e6) == 50
    assert profiles.percentile_of(profile, "total_length", 2.0e6) == 0.0
    assert profiles.percentile_of(profile, "total_length", 4.0e6) == 100.0
    midway = profiles.percentile_of(profile, "total_length", 2.825e6)  # halfway between p50 and p75
    assert midway == pytest.approx(62.5)
    assert profiles.quantile(profile, "contigs", 50) == 48


def test_percentile_on_ties():
    profile = {"quantiles": [0, 50, 100], "metrics": {"x": {"n": 10, "q": [5, 5, 9]}}}
    assert profiles.percentile_of(profile, "x", 5) == 25  # middle of the run of equal values


def test_profile_from_rows_converts_gc_fraction():
    rows = [{"total_length": str(2_800_000 + i * 1000), "number": str(40 + i), "N50": "200000", "N90": "50000",
             "GC_Content": "0.3276", "Completeness_General": "99", "Contamination": "0.5"} for i in range(40)]
    rows.append({"total_length": "NA", "number": "", "N50": "x", "GC_Content": "NA"})
    profile = profiles.profile_from_rows("Staphylococcus aureus", rows, "test")
    assert profile["n_genomes"] == 41
    assert profile["metrics"]["total_length"]["n"] == 40          # the unusable row is skipped
    assert profile["metrics"]["gc_percent"]["q"][7] == pytest.approx(32.76)
    assert profile["slug"] == "staphylococcus_aureus"


def test_build_profile_through_atb(app, tmp_path, monkeypatch):
    import stubs

    rows = [{"sample_accession": f"S{i}", "sylph_species": "Escherichia coli", "hq_filter": "PASS",
             "total_length": 5_000_000 + i * 1000, "number": 80 + i, "N50": 150_000, "N90": 40_000,
             "GC_Content": 0.507, "Completeness_General": 99.5, "Contamination": 0.3, "mlst_status": "PERFECT"}
            for i in range(50)]
    rows += [{"sample_accession": "BAD", "sylph_species": "Escherichia coli", "hq_filter": "CONTAMINATION_FAIL",
              "total_length": 9_000_000, "number": 900, "N50": 9000, "N90": 2000, "GC_Content": 0.47}]
    monkeypatch.setenv("STUB_ATB_TABLE", str(stubs.write_atb_table(tmp_path / "atb.tsv", rows)))
    profile = profiles.build_profile(app.cfg, app.tools, "Escherichia coli")
    assert profile["n_genomes"] == 50                         # only the high-quality rows
    assert profiles.load_profile(app.cfg, "escherichia  COLI".replace("  ", " ")) is not None
    assert "9.9.9" in profile["source"]
    with pytest.raises(UserError) as err:
        profiles.build_profile(app.cfg, app.tools, "Nonexistent species")
    assert "no high-quality genomes" in err.value.message


def test_small_profiles_are_ignored(app):
    tiny = dict(FIXTURE_PROFILE, species="Rare bug", slug="rare_bug", n_genomes=5)
    profiles.save_profile(app.cfg, tiny)
    assert profiles.load_profile(app.cfg, "Rare bug") is None
    assert profiles.load_profile(app.cfg, "Staphylococcus aureus")["n_genomes"] == 50000


# -- MLST ----------------------------------------------------------------------------
def test_parse_mlst_full_layout():
    text = "FILE\tSCHEME\tST\tSTATUS\tSCORE\tALLELES\nx.fa\tsaureus\t8\tPERFECT\t100\tarcC(3);aroE(3);glpF(1)\n"
    parsed = parse_mlst_output(text)
    assert parsed == {"scheme": "saureus", "st": "8", "status": "PERFECT", "score": 100,
                      "alleles": {"arcC": "3", "aroE": "3", "glpF": "1"}}


def test_parse_mlst_classic_layout_and_derived_status():
    assert parse_mlst_output("x.fa\tsaureus\t8\tarcC(3)\taroE(3)\n")["status"] == "EXACT"
    assert parse_mlst_output("x.fa\tsaureus\t-\tarcC(~3)\taroE(3)\n")["status"] == "NOVEL"
    assert parse_mlst_output("x.fa\tsaureus\t-\tarcC(3,5)\taroE(3)\n")["status"] == "MIXED"
    assert parse_mlst_output("x.fa\tsaureus\t-\tarcC(-)\taroE(3)\n")["status"] == "INCOMPLETE"
    none = parse_mlst_output("x.fa\t-\t-\n")
    assert none["scheme"] is None and none["st"] is None and none["status"] == "NONE"
    with pytest.raises(ValueError):
        parse_mlst_output("")


def test_scheme_species_lookup(stub_root):
    exe = str(stub_root / "bin" / "mlst")
    assert scheme_species(exe, "saureus") == ("Staphylococcus aureus", "Staphylococcus")
    assert scheme_species(exe, "klebsiella") == (None, "Klebsiella")       # two species share the scheme
    assert scheme_species(exe, "achromobacter") == (None, "Achromobacter")  # genus-level scheme
    assert scheme_species(exe, "ecoli_achtman_4") == ("Escherichia coli", "Escherichia")
    assert scheme_species(exe, "unknown_scheme") == (None, None)
    assert scheme_species(None, None) == (None, None)
    from asmgate.mlst import scheme_table

    assert scheme_table(exe, "klebsiella") == ({"Klebsiella pneumoniae", "Klebsiella oxytoca"}, {"Klebsiella"})
    assert scheme_table(None, "ecoli")[1] == {"Escherichia", "Shigella"}


# -- calibration ---------------------------------------------------------------------
def test_scores_on_known_values():
    assert calibration.brier([1.0, 0.0], [1, 0]) == 0.0
    assert calibration.brier([0.5, 0.5], [1, 0]) == 0.25
    assert calibration.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert calibration.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert calibration.auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5
    assert math.isnan(calibration.auroc([0.5, 0.6], [1, 1]))
    # always 90% sure and always right: confidence is 0.1 too low
    assert calibration.ece([0.9] * 10, [1] * 10) == pytest.approx(0.1)


def test_platt_scaling_fixes_overconfidence():
    import random

    rng = random.Random(3)
    truth = [rng.random() for _ in range(2000)]                      # true chance of 'proceed'
    labels = [1 if rng.random() < t else 0 for t in truth]
    # an over-confident model: pushes every probability towards 0 or 1
    over = [1 / (1 + math.exp(-4 * math.log(t / (1 - t)))) if 0 < t < 1 else t for t in truth]
    a, b = calibration.fit_platt(over, labels)
    fixed = [calibration.apply_platt(p, a, b) for p in over]
    assert a < 0.5                                                   # shrinks the logits back
    assert calibration.ece(fixed, labels) < calibration.ece(over, labels) / 2
    assert calibration.fit_platt([0.5] * 5, [1, 0, 1, 0, 1]) == (1.0, 0.0)   # too little data: identity


def test_calibration_file_roundtrip(tmp_path):
    calibration.save_calibration(tmp_path, "llm_logprobs:m", 0.5, 0.1, 100)
    assert calibration.load_calibration(tmp_path)["llm_logprobs:m"] == {"a": 0.5, "b": 0.1, "n": 100}
    assert calibration.load_calibration(tmp_path / "nowhere") == {}


# -- read simulation -----------------------------------------------------------------
def test_simulate_downsample_mix(tmp_path):
    genome = write_assembly(tmp_path / "g.fa", [20_000, 10_000], seed=5)
    made = simulate.simulate_reads(str(genome), str(tmp_path / "main"), depth=20, seed=2)
    assert made["pairs"] == 20 * 30_000 // 300
    assert simulate.count_pairs(made["r1"]) == made["pairs"] == simulate.count_pairs(made["r2"])
    with gzip.open(made["r1"], "rt") as handle:
        name, seq, plus, qual = (handle.readline().strip() for _ in range(4))
    assert name.endswith("/1") and len(seq) == 150 == len(qual) and plus == "+"

    half = simulate.downsample(made["r1"], made["r2"], str(tmp_path / "half"), 0.5, seed=4)
    assert 0.4 * made["pairs"] < half["pairs_out"] < 0.6 * made["pairs"]
    assert simulate.count_pairs(half["r1"]) == half["pairs_out"]

    other_genome = write_assembly(tmp_path / "o.fa", [15_000], gc=0.6, seed=9)
    other = simulate.simulate_reads(str(other_genome), str(tmp_path / "other"), depth=40, seed=3, name="contam")
    mixed = simulate.mix(made["r1"], made["r2"], other["r1"], other["r2"], str(tmp_path / "mixed"), 0.2, seed=6)
    assert 0.15 < mixed["achieved_fraction"] < 0.25
    assert simulate.count_pairs(mixed["r1"]) == mixed["pairs_main"] + mixed["pairs_contaminant"]


def test_simulated_reads_come_from_the_genome(tmp_path):
    genome = write_assembly(tmp_path / "g.fa", [5000], seed=11)
    sequence = "".join(line.strip() for line in genome.read_text().splitlines()[1:])
    made = simulate.simulate_reads(str(genome), str(tmp_path / "r"), depth=10, error_rate=0.0, seed=1)
    with gzip.open(made["r1"], "rt") as h1, gzip.open(made["r2"], "rt") as h2:
        for _ in range(20):
            read1 = [h1.readline().strip() for _ in range(4)][1]
            read2 = [h2.readline().strip() for _ in range(4)][1]
            forward = read1 in sequence and simulate.revcomp(read2) in sequence
            reverse = simulate.revcomp(read1) in sequence and read2 in sequence
            assert forward or reverse   # the pair faces inward on one strand or the other


def test_mismatched_pairs_fail_clearly(tmp_path):
    genome = write_assembly(tmp_path / "g.fa", [5000], seed=1)
    a = simulate.simulate_reads(str(genome), str(tmp_path / "a"), depth=6, seed=1)
    b = simulate.simulate_reads(str(genome), str(tmp_path / "b"), depth=12, seed=1)
    with pytest.raises(UserError) as err:
        simulate.downsample(a["r1"], b["r2"], str(tmp_path / "x"), 0.5)
    assert "not a matching pair" in err.value.message
    with pytest.raises(UserError):
        simulate.downsample(a["r1"], a["r2"], str(tmp_path / "y"), 1.5)


def test_typical_fixture_is_typical(tmp_path):
    stats = assembly_stats(write_assembly(tmp_path / "t.fa", typical_lengths()))
    assert stats["total_length"] == 2_800_000 and stats["contigs"] == 48 and stats["n50"] == 250_000
    assert json.dumps(stats)  # everything in it is plain JSON
