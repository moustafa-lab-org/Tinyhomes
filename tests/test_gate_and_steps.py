"""QC findings, the three-zone gate, and the pipeline steps with their enforcement."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from pathlib import Path

import pytest
from conftest import typical_lengths, write_assembly

from asmgate import gate, qc, steps
from asmgate.app import App
from asmgate.config import load_config
from asmgate.gate import backends
from asmgate.gate.backends import BackendResult
from asmgate.pipeline import run_pipeline
from asmgate.tools import UserError

SPECIES = "Staphylococcus aureus"


def run(coro):
    return asyncio.run(coro)


def fragmented_lengths() -> list[int]:
    return [9000] * 300 + [1000] * 100          # 2.8 Mb in 400 contigs, N50 9 kb


def contaminated_lengths() -> list[int]:
    return typical_lengths() + [4000] * 150     # +0.6 Mb of extra short contigs


# -- QC ------------------------------------------------------------------------------
def test_qc_typical_assembly(app, tmp_path):
    record = qc.run_qc(app, write_assembly(tmp_path / "ok.fa", typical_lengths()), SPECIES)
    assert record["species_source"] == "user"
    assert record["profile"]["n_genomes"] == 50000
    assert record["hard_failures"] == [] and record["not_clear"] == []
    assert {c["band"] for c in record["comparisons"].values()} == {"typical"}
    flags = {f["metric"]: f["flag"] for f in record["findings"]}
    assert flags["total_length"] == flags["contigs"] == flags["n50"] == flags["gc_percent"] == "typical"
    assert "TYPICAL" in record["findings"][0]["text"]
    assert any("51x" in f["text"] for f in record["findings"]) is False  # no shovill.log beside this file


def test_qc_fragmented_assembly_is_borderline(app, tmp_path):
    record = qc.run_qc(app, write_assembly(tmp_path / "frag.fa", fragmented_lengths()), SPECIES)
    assert record["hard_failures"] == []
    assert record["comparisons"]["contigs"]["band"] in {"unusual", "extreme"}
    assert record["comparisons"]["n50"]["band"] in {"unusual", "extreme"}
    assert any("contig count" in reason for reason in record["not_clear"])
    text = " ".join(f["text"] for f in record["findings"])
    assert "more fragmented than" in text and "lower than" in text


def test_qc_hard_limits(app, tmp_path):
    tiny = qc.run_qc(app, write_assembly(tmp_path / "tiny.fa", [30_000, 20_000]), SPECIES)
    assert any("under the 100 kb minimum" in f for f in tiny["hard_failures"])
    assert any("the species median" in f for f in tiny["hard_failures"])        # 0.02x the median
    shattered = qc.run_qc(app, write_assembly(tmp_path / "many.fa", [1200] * 2400), SPECIES)
    assert any("2,400 contigs" in f for f in shattered["hard_failures"])
    assert any("N50" in f for f in shattered["hard_failures"])
    wrong_gc = qc.run_qc(app, write_assembly(tmp_path / "gc.fa", typical_lengths(), gc=0.50), SPECIES)
    assert any("GC content" in f for f in wrong_gc["hard_failures"])
    empty = tmp_path / "empty.fa"
    empty.write_text(">only_header\n")
    assert qc.run_qc(app, empty, SPECIES)["hard_failures"] == ["the assembly file contains no sequences"]


def test_qc_infers_species_from_mlst_and_handles_unknown(app, tmp_path):
    path = write_assembly(tmp_path / "ok.fa", typical_lengths())
    record = qc.run_qc(app, path, "")
    assert (record["species"], record["species_source"]) == (SPECIES, "mlst")
    assert record["profile"] is not None
    unknown = qc.run_qc(app, path, "Staphylococcus unheardof")
    assert unknown["profile"] is None
    assert unknown["not_clear"] == ["no species reference profile to compare against"]
    assert any("No species reference profile" in f["text"] for f in unknown["findings"])


def test_mlst_cross_checks_the_stated_species(app, tmp_path):
    path = write_assembly(tmp_path / "ok.fa", typical_lengths())          # the stand-in mlst types it as S. aureus
    agrees = qc.run_qc(app, path, SPECIES)
    assert "mlst_genus_mismatch" not in agrees["extras"] and agrees["not_clear"] == []
    gtdb_name = qc.run_qc(app, path, "Staphylococcus_A aureus")           # GTDB-style genus suffix still agrees
    assert "mlst_genus_mismatch" not in gtdb_name["extras"]
    mislabelled = qc.run_qc(app, path, "Escherichia coli")
    assert mislabelled["extras"]["mlst_genus_mismatch"] == {"scheme": "saureus", "scheme_genera": ["Staphylococcus"], "st": "8"}
    assert any("another genus (Staphylococcus)" in reason for reason in mislabelled["not_clear"])
    finding = next(f for f in mislabelled["findings"] if f["metric"] == "species_check")
    assert finding["flag"] == "extreme" and "sample mix-up" in finding["text"]
    assert gate.decide(app.cfg, mislabelled)["decision"] == "review"      # never a clear pass
    # a scheme shared by several genera, or a weak match, is not evidence of a mix-up
    assert qc.genus_mismatch("Shigella sonnei", {"scheme_genera": ["Escherichia", "Shigella"], "mlst_status": "PERFECT"}) is None
    assert qc.genus_mismatch("Escherichia coli", {"scheme_genera": ["Staphylococcus"], "mlst_status": "BAD"}) is None
    assert qc.genus_mismatch("Escherichia coli", {"scheme_genera": [], "mlst_status": "NONE"}) is None


def test_reads_based_size_check(app, reads, tmp_path):
    from asmgate.gate import rules

    limits = app.cfg.get("gate.rules")
    stats = {"total_length": 4_640_000}
    assert rules.size_vs_reads_outlier(stats, {"est_genome_size": 2_780_000, "est_depth": 50}, limits) == pytest.approx(1.669, abs=1e-3)
    assert rules.size_vs_reads_outlier(stats, {"est_genome_size": 4_180_000, "est_depth": 37}, limits) is None   # inside the band
    assert rules.size_vs_reads_outlier(stats, {"est_genome_size": 2_780_000, "est_depth": 12}, limits) is None   # too shallow to trust
    assert rules.size_vs_reads_outlier(stats, {"est_depth": 50}, limits) is None
    # contaminated-looking assembly made without a species: Shovill estimated 2.76 Mb, the assembly is 3.4 Mb
    r1, r2 = reads("unknown", typical_lengths() + [4000] * 300)
    path = run(steps.assemble(app, "unknown", r1, r2, wait_s=60))["assembly"]
    record = qc.run_qc(app, Path(path), "Staphylococcus unheardof")
    assert record["extras"]["est_genome_size"] == 2760435
    assert any("estimated from the reads" in reason for reason in record["not_clear"])
    assert any(f["metric"] == "size_vs_reads" for f in record["findings"])
    # with the species given, Shovill was handed the size, so there is no read-based estimate to compare with
    r1, r2 = reads("known", typical_lengths())
    path = run(steps.assemble(app, "known", r1, r2, species=SPECIES, wait_s=60))["assembly"]
    assert "est_genome_size" not in qc.run_qc(app, Path(path), SPECIES)["extras"]


def test_low_coverage_contigs_block_a_clear_pass(app, tmp_path):
    lengths = typical_lengths()
    coverages = [50.0] * 8 + [5.0] * 40     # the 40 small contigs (0.8 Mb, 29%) sit at a tenth of the depth
    record = qc.run_qc(app, write_assembly(tmp_path / "cov.fa", lengths, coverages=coverages), SPECIES)
    assert any("less than half the typical coverage" in reason for reason in record["not_clear"])
    finding = next(f for f in record["findings"] if f["metric"] == "coverage")
    assert finding["flag"] == "unusual" and "29% of the assembly (40 contigs, 800 kb)" in finding["text"]
    # a small foreign fraction with a different GC is described, and is enough to leave the clear zone
    lengths = typical_lengths() + [8000] * 5                                # +40 kb, 1.4% of the assembly
    path = write_assembly(tmp_path / "trace.fa", lengths, coverages=[50.0] * 48 + [4.0] * 5)
    text = path.read_text().split(">")
    spiked = ">".join(text[:49] + [block.split("\n", 1)[0] + "\n" + "GC" * 4000 + "\n" for block in text[49:]])
    path.write_text(spiked)
    trace = qc.run_qc(app, path, SPECIES)
    finding = next(f for f in trace["findings"] if f["metric"] == "coverage")
    assert "1.4% of the assembly (5 contigs, 40 kb)" in finding["text"] and "100.0% GC against" in finding["text"]
    assert any("1.4% of the assembly" in reason for reason in trace["not_clear"])


# -- gate ----------------------------------------------------------------------------
def fake_backend(p, note=""):
    def backend(cfg, record):
        return BackendResult(p, note, {"latency_s": 0.01, "calls": 1})
    return backend


def test_gate_zones_with_rules_only(app, tmp_path):
    ok = qc.run_qc(app, write_assembly(tmp_path / "ok.fa", typical_lengths()), SPECIES)
    assert gate.decide(app.cfg, ok)["decision"] == "proceed"
    assert gate.decide(app.cfg, ok)["zone"] == "clear_pass"
    frag = qc.run_qc(app, write_assembly(tmp_path / "frag.fa", fragmented_lengths()), SPECIES)
    borderline = gate.decide(app.cfg, frag)                       # config backend is "review"
    assert (borderline["decision"], borderline["zone"], borderline["decided_by"]) == ("review", "borderline", "rules")
    tiny = qc.run_qc(app, write_assembly(tmp_path / "tiny.fa", [30_000, 20_000]), SPECIES)
    stopped = gate.decide(app.cfg, tiny)
    assert (stopped["decision"], stopped["zone"]) == ("stop", "hard_limit")
    assert "Hard limit broken" in stopped["reason"]


@pytest.mark.parametrize("p,expected", [(0.95, "proceed"), (0.80, "proceed"), (0.5, "review"),
                                        (0.20, "stop"), (0.03, "stop")])
def test_gate_thresholds_on_borderline(app, tmp_path, monkeypatch, p, expected):
    monkeypatch.setitem(backends.BACKENDS, "fake", fake_backend(p))
    frag = qc.run_qc(app, write_assembly(tmp_path / "frag.fa", fragmented_lengths()), SPECIES)
    decision = gate.decide(app.cfg, frag, backend="fake")
    assert decision["decision"] == expected
    assert decision["p_proceed"] == pytest.approx(p)
    assert decision["confidence"] == pytest.approx(max(p, 1 - p))
    assert "fit to annotate" in decision["reason"]


def test_gate_never_passes_when_the_model_is_unavailable(app, tmp_path, monkeypatch):
    frag = qc.run_qc(app, write_assembly(tmp_path / "frag.fa", fragmented_lengths()), SPECIES)
    monkeypatch.setitem(backends.BACKENDS, "fake", fake_backend(None, "server down"))
    assert gate.decide(app.cfg, frag, backend="fake")["decision"] == "review"

    def explode(cfg, record):
        raise RuntimeError("boom")

    monkeypatch.setitem(backends.BACKENDS, "fake", explode)
    crashed = gate.decide(app.cfg, frag, backend="fake")
    assert crashed["decision"] == "review" and "RuntimeError" in crashed["reason"]
    # the real probability-readout backend with no server behind it also ends in review
    unreachable = gate.decide(app.cfg, frag, backend="llm_logprobs")
    assert unreachable["decision"] == "review" and "Cannot reach the model server" in unreachable["reason"]
    with pytest.raises(UserError):
        gate.decide(app.cfg, frag, backend="no_such_backend")


def test_gate_modes_and_calibration(app, tmp_path, monkeypatch):
    ok = qc.run_qc(app, write_assembly(tmp_path / "ok.fa", typical_lengths()), SPECIES)
    tiny = qc.run_qc(app, write_assembly(tmp_path / "tiny.fa", [30_000, 20_000]), SPECIES)
    monkeypatch.setitem(backends.BACKENDS, "fake", fake_backend(0.1))
    assert gate.decide(app.cfg, ok, backend="fake")["decided_by"] == "rules"              # clear pass: model not asked
    assert gate.decide(app.cfg, ok, backend="fake", mode="model_only")["decision"] == "stop"   # model asked for everything
    assert gate.decide(app.cfg, tiny, backend="fake", mode="model_only")["zone"] == "hard_limit"  # hard limits still apply
    frag = qc.run_qc(app, write_assembly(tmp_path / "frag.fa", fragmented_lengths()), SPECIES)
    monkeypatch.setitem(backends.BACKENDS, "fake", fake_backend(0.7))
    assert gate.decide(app.cfg, frag, backend="fake")["decision"] == "review"
    from asmgate.gate import calibration

    calibration.save_calibration(app.cfg.home, "fake", 3.0, 0.0, 100)                     # sharpen: 0.7 -> 0.93
    sharpened = gate.decide(app.cfg, frag, backend="fake")
    assert sharpened["decision"] == "proceed" and sharpened["calibrated"] and sharpened["p_raw"] == 0.7


# -- steps: assemble, gate enforcement, annotate ---------------------------------------
def test_assemble_qc_gate_annotate_happy_path(app, reads):
    r1, r2 = reads("good", typical_lengths())
    assembled = run(steps.assemble(app, "good", r1, r2, wait_s=60))
    assert assembled["status"] == "done" and assembled["contigs"] == 48 and assembled["est_depth"] == 51
    assert assembled["tool"] == "shovill 9.9.9" and "assembly_qc" in assembled["next"]
    path = assembled["assembly"]
    assert Path(path).is_relative_to(app.cfg.runs_dir / "good")

    refused = run(steps.annotate(app, path, wait_s=60))
    assert refused["status"] == "refused" and "qc_gate" in refused["next"]

    checked = steps.assembly_qc(app, path, SPECIES)
    assert checked["hard_limits"] == "all passed" and checked["reference_genomes"] == 50000
    assert any("Estimated read depth 51x" in f for f in checked["findings"])
    decided = steps.qc_gate(app, path, SPECIES)
    assert decided["decision"] == "proceed" and decided["next"] == gate.NEXT_HINT["proceed"]

    annotated = run(steps.annotate(app, path, wait_s=60))
    assert annotated["status"] == "done" and annotated["sample_id"] == "good"
    assert annotated["summary"]["CDS"] == 2619 and annotated["summary"]["hypothetical_fraction"] == 0.5
    assert annotated["summary"]["organism"].startswith("Staphylococcus aureus")
    assert Path(annotated["files"]["gff"]).is_file()

    again = run(steps.assemble(app, "good", r1, r2, wait_s=60))
    assert again["cached"] is True and again["assembly"] == path
    typed = steps.mlst(app, path)
    assert typed["st"] == "8" and typed["mlst_status"] == "PERFECT" and typed["species_guess"] == SPECIES


def test_annotate_is_blocked_after_stop_or_review_and_unblocked_by_override(app, reads):
    r1, r2 = reads("frag", fragmented_lengths())
    path = run(steps.assemble(app, "frag", r1, r2, wait_s=60))["assembly"]
    decided = steps.qc_gate(app, path, SPECIES)
    assert decided["decision"] == "review"
    refused = run(steps.annotate(app, path, wait_s=60))
    assert refused["status"] == "refused" and refused["gate_decision"] == "review"
    assert "Do not retry" in refused["next"]

    from asmgate.fasta import file_sha256

    app.store.record_override(file_sha256(path), "proceed", "reviewer", "looked at the contigs, plasmid-rich isolate")
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "done"
    app.store.record_override(file_sha256(path), "stop", "reviewer", "changed my mind")
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "refused"   # blocked again, even though cached


def test_a_pass_belongs_to_the_exact_file(app, reads):
    r1, r2 = reads("good", typical_lengths())
    path = run(steps.assemble(app, "good", r1, r2, wait_s=60))["assembly"]
    assert steps.qc_gate(app, path, SPECIES)["decision"] == "proceed"
    with open(path, "a") as handle:
        handle.write(">sneaked_in\n" + "ACGT" * 500 + "\n")
    refused = run(steps.annotate(app, path, wait_s=60))
    assert refused["status"] == "refused" and "No quality-gate decision" in refused["reason"]


def test_session_scoped_gate(home, reads):
    first = App.create(load_config(overrides={"server.require_session_gate": True}))
    r1, r2 = reads("good", typical_lengths())
    path = run(steps.assemble(first, "good", r1, r2, wait_s=60))["assembly"]
    assert steps.qc_gate(first, path, SPECIES)["decision"] == "proceed"
    second = App.create(load_config(overrides={"server.require_session_gate": True}))   # a new server session
    assert run(steps.annotate(second, path, wait_s=60))["status"] == "refused"
    assert run(steps.annotate(first, path, wait_s=60))["status"] == "done"
    relaxed = App.create(load_config())                                                 # default: any session counts
    assert run(steps.annotate(relaxed, path, wait_s=60))["status"] == "done"


def test_input_problems_come_back_with_a_fix(app, reads, tmp_path):
    r1, r2 = reads("good", typical_lengths())
    for call, fragment in [
        (lambda: run(steps.assemble(app, "bad name!", r1, r2)), "sample_id"),
        (lambda: run(steps.assemble(app, "s", r1, r1)), "same file"),
        (lambda: run(steps.assemble(app, "s", r1, str(tmp_path / "missing_R2.fastq.gz"))), "does not exist"),
        (lambda: run(steps.assemble(app, "s", r1, r2, assembler="velvet")), "Unknown assembler"),
        (lambda: steps.assembly_qc(app, r1), "does not look like"),
        (lambda: steps.qc_gate(app, ""), "No assembly FASTA path"),
        (lambda: run(steps.job_status(app, "nope")), "no job"),
        (lambda: run(steps.job_status(app, "../../etc")), "no job"),
    ]:
        with pytest.raises(UserError) as err:
            call()
        assert fragment in err.value.message
        assert err.value.as_dict()["status"] == "error"


def test_failed_tools_are_explained(app, reads, monkeypatch):
    r1, r2 = reads("good", typical_lengths())
    monkeypatch.setenv("STUB_SHOVILL_FAIL", "1")
    failed = run(steps.assemble(app, "good", r1, r2, wait_s=60))
    assert failed["status"] == "failed" and "memory" in failed["fix"] and "ran out of memory" in failed["log_tail"]
    monkeypatch.delenv("STUB_SHOVILL_FAIL")
    path = run(steps.assemble(app, "good", r1, r2, wait_s=60))["assembly"]     # a failure is not cached
    steps.qc_gate(app, path, SPECIES)
    monkeypatch.setenv("STUB_PROKKA_FAIL", "1")
    failed = run(steps.annotate(app, path, wait_s=60))
    assert failed["status"] == "failed" and "prokka --setupdb" in failed["fix"]


def test_species_sets_the_genome_size_and_low_depth_failures_are_explained(app, reads, monkeypatch):
    r1, r2 = reads("thin", typical_lengths())
    monkeypatch.setenv("STUB_SHOVILL_LOWDEPTH", "1")
    failed = run(steps.assemble(app, "thin", r1, r2, wait_s=60))
    assert failed["status"] == "failed" and "16,398 bp" in failed["fix"] and "species filled in" in failed["fix"]
    fixed = run(steps.assemble(app, "thin", r1, r2, species=SPECIES, wait_s=60))
    assert fixed["status"] == "done"
    commands = [json.loads(path.read_text())["cmd"] for path in sorted((app.cfg.home / "jobs").glob("assemble-*/job.json"),
                                                                       key=lambda p: p.stat().st_mtime)]
    assert "--gsize" not in commands[0]
    assert commands[1][commands[1].index("--gsize") + 1] == "2800000"       # the species profile's median length
    unknown = run(steps.assemble(app, "thin2", r1, r2, species="Unheardof species", wait_s=60))
    assert unknown["status"] == "failed"                                    # no profile, so no size to give


def test_long_jobs_hand_back_a_job_id_and_can_be_rejoined(app, reads, monkeypatch):
    r1, r2 = reads("slow", typical_lengths())
    monkeypatch.setenv("STUB_DELAY", "2")
    started = run(steps.assemble(app, "slow", r1, r2, wait_s=0.2))
    assert started["status"] == "running" and started["job_id"].startswith("assemble-")
    assert "job_status" in started["next"]
    joined = run(steps.assemble(app, "slow", r1, r2, wait_s=0.2))             # same inputs: no second job
    assert joined["job_id"] == started["job_id"]
    assert len(list((app.cfg.home / "jobs").iterdir())) == 1
    done = run(steps.job_status(app, started["job_id"], wait_s=30))
    assert done["status"] == "done" and done["contigs"] == 48
    assert run(steps.assemble(app, "slow", r1, r2, wait_s=0.2))["cached"] is True


def test_a_killed_job_is_reported_as_lost(app, reads, monkeypatch):
    r1, r2 = reads("doomed", typical_lengths())
    monkeypatch.setenv("STUB_DELAY", "30")
    started = run(steps.assemble(app, "doomed", r1, r2, wait_s=0.5))
    job_dir = app.cfg.home / "jobs" / started["job_id"]
    for name in ("child.pid", "runner.pid"):
        deadline = time.time() + 5
        while not (job_dir / name).exists() and time.time() < deadline:
            time.sleep(0.05)
    os.kill(int((job_dir / "runner.pid").read_text()), signal.SIGKILL)
    os.kill(int((job_dir / "child.pid").read_text()), signal.SIGKILL)
    lost = run(steps.job_status(app, started["job_id"], wait_s=5))
    assert lost["status"] == "failed" and "stopped without reporting" in lost["error"]
    assert "Call assemble again" in lost["fix"]


def test_old_mlst_without_full_option(app, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MLST_OLD", "1")
    typed = steps.mlst(app, str(write_assembly(tmp_path / "ok.fa", typical_lengths())))
    assert typed["st"] == "8" and typed["mlst_status"] == "EXACT" and typed["score"] is None


def test_hints_can_be_switched_off(home, reads):
    quiet = App.create(load_config(overrides={"server.hints": False}))
    r1, r2 = reads("good", typical_lengths())
    assembled = run(steps.assemble(quiet, "good", r1, r2, wait_s=60))
    assert "next" not in assembled
    assert "next" not in steps.assembly_qc(quiet, assembled["assembly"], SPECIES)
    assert "next" not in steps.qc_gate(quiet, assembled["assembly"], SPECIES)


def test_prokka_gets_compliant_names_for_long_contig_ids(app, tmp_path):
    path = tmp_path / "long.fa"
    body = "".join(f">a_very_long_contig_name_that_exceeds_thirty_seven_chars_{i}\n{'ACGT' * 20000}\n" for i in range(35))
    path.write_text(body)
    from asmgate.fasta import file_sha256

    app.store.record_override(file_sha256(path), "proceed", "test", "to reach prokka")
    annotated = run(steps.annotate(app, str(path), sample_id="longnames", wait_s=60))
    assert annotated["status"] == "done" and "renamed" in annotated["note"]
    job = json.loads(next((app.cfg.home / "jobs").glob("annotate-*/job.json")).read_text())
    assert "--compliant" in job["cmd"] and "PATH" in job["env_overrides"]
    assert not any("KEY" in key for key in job["env_overrides"])   # the job file holds no secrets from the environment


# -- the no-model pipeline -------------------------------------------------------------
def test_pipeline_outcomes(app, reads):
    r1, r2 = reads("good", typical_lengths())
    good = run_pipeline(app, sample_id="good", r1=r1, r2=r2, species=SPECIES)
    assert (good["outcome"], good["decision"], good["annotated"]) == ("annotated", "proceed", True)
    assert good["run_mlst"]["st"] == "8"
    r1, r2 = reads("contam", contaminated_lengths())
    held = run_pipeline(app, sample_id="contam", r1=r1, r2=r2, species=SPECIES)
    assert (held["outcome"], held["annotated"]) == ("held:review", False) and "annotate" not in held
    r1, r2 = reads("tiny", [30_000, 20_000])
    stopped = run_pipeline(app, sample_id="tiny", r1=r1, r2=r2, species=SPECIES)
    assert stopped["outcome"] == "held:stop"
    broken = run_pipeline(app, sample_id="x", r1="/nope_R1.fastq.gz", r2="/nope_R2.fastq.gz")
    assert broken["outcome"] == "failed" and broken["failed_step"] == "assemble"
    from_file = run_pipeline(app, assembly=good["assembly"], species=SPECIES, sample_id="good")
    assert from_file["outcome"] == "annotated" and "assemble" not in from_file
