"""Regression tests for faults found in the first real runs (October 2026).

1. AllTheBacteria stores GC as CheckM2 reports it: two decimals of a fraction, so whole percentages.
   A species' reference range was then "33" from end to end, a measured 32.8% fell outside it, and
   every normal genome was sent to the decision model as an EXTREME case.
2. A person's override was replaced by the next gate run, so `asmgate override` followed by
   `asmgate run` still refused to annotate.
"""
from __future__ import annotations

import asyncio
import json

from conftest import FIXTURE_PROFILE, typical_lengths, write_assembly

from asmgate import cli, profiles, steps
from asmgate.fasta import file_sha256
from asmgate.pipeline import run_pipeline

SPECIES = "Staphylococcus aureus"


def run(coro):
    return asyncio.run(coro)


def fragmented_lengths() -> list[int]:
    return [9000] * 300 + [1000] * 100          # 2.8 Mb in 400 contigs, N50 9 kb: borderline


def use_atb_style_gc(home, *, with_resolution_field: bool) -> None:
    """Replace the fixture's GC reference with whole percentages, as AllTheBacteria has them."""
    profile = json.loads(json.dumps(FIXTURE_PROFILE))
    gc = profile["metrics"]["gc_percent"]
    gc["q"] = [32.0] + [33.0] * (len(profile["quantiles"]) - 1)
    if with_resolution_field:
        gc["resolution"] = 1.0
    (home / "profiles" / "staphylococcus_aureus.json").write_text(json.dumps(profile))


# -- 1. reference GC recorded as whole percentages ---------------------------------------------
def test_grid_step_recognises_rounded_values():
    assert profiles.grid_step([33.0, 33.0, 32.0, 34.0]) == 1.0
    assert profiles.grid_step([32.7, 32.8, 33.1]) == 0.1
    assert profiles.grid_step([32.76, 32.81, 33.02]) is None
    assert profiles.grid_step([]) is None
    assert profiles.grid_step([0.29 * 100, 0.57 * 100]) == 1.0     # 28.999999999999996 and 56.99999999999999


def test_profile_built_from_two_decimal_gc_records_its_resolution():
    rows = [{"sample_accession": f"S{i}", "total_length": "2800000", "number": "40", "N50": "200000",
             "GC_Content": "0.33" if i % 50 else "0.32"} for i in range(200)]
    built = profiles.profile_from_rows(SPECIES, rows, "test")
    assert built["metrics"]["gc_percent"]["resolution"] == 1.0
    assert set(built["metrics"]["gc_percent"]["q"]) <= {32.0, 33.0}
    rows = [{"sample_accession": f"S{i}", "GC_Content": f"{0.3270 + i * 1e-5:.5f}"} for i in range(200)]
    assert profiles.profile_from_rows(SPECIES, rows, "test")["metrics"]["gc_percent"]["resolution"] is None


def test_normal_genome_is_a_clear_pass_when_reference_gc_is_in_whole_percentages(home, app, tmp_path):
    good = write_assembly(tmp_path / "good.fa", typical_lengths(), gc=0.328)
    for with_field in (False, True):          # a profile built before the fix, and one built after
        use_atb_style_gc(home, with_resolution_field=with_field)
        checked = steps.assembly_qc(app, str(good), SPECIES)
        gc_finding = next(text for text in checked["findings"] if text.startswith("GC content"))
        assert gc_finding.endswith("TYPICAL.") and "whole percentages" in gc_finding, gc_finding
        decided = steps.qc_gate(app, str(good), SPECIES)
        assert decided["decision"] == "proceed" and decided["decided_by"] == "rules", decided


def test_gc_a_few_points_off_is_still_flagged_with_whole_percentage_reference(home, app, tmp_path):
    use_atb_style_gc(home, with_resolution_field=True)
    odd = write_assembly(tmp_path / "odd.fa", typical_lengths(), gc=0.36)       # 3 points above
    checked = steps.assembly_qc(app, str(odd), SPECIES)
    gc_finding = next(text for text in checked["findings"] if text.startswith("GC content"))
    assert "EXTREME" in gc_finding and "above" in gc_finding, gc_finding
    assert steps.qc_gate(app, str(odd), SPECIES)["decision"] == "review"         # borderline, no model here
    wrong = write_assembly(tmp_path / "wrong.fa", typical_lengths(), gc=0.43)    # 10 points: a hard limit
    assert steps.qc_gate(app, str(wrong), SPECIES)["decision"] == "stop"


def test_continuous_reference_gc_is_compared_as_measured(app, tmp_path):
    good = write_assembly(tmp_path / "good.fa", typical_lengths(), gc=0.3276)
    checked = steps.assembly_qc(app, str(good), SPECIES)
    gc_finding = next(text for text in checked["findings"] if text.startswith("GC content"))
    assert gc_finding.endswith("TYPICAL.") and "whole percentages" not in gc_finding
    high = write_assembly(tmp_path / "high.fa", typical_lengths(), gc=0.334)     # above the 99.5th percentile
    checked = steps.assembly_qc(app, str(high), SPECIES)
    assert any(text.startswith("GC content") and "EXTREME" in text for text in checked["findings"])


# -- 2. a person's override stands until a person changes it ------------------------------------
def test_override_survives_the_gate_running_again(app, reads):
    r1, r2 = reads("frag", fragmented_lengths())
    path = run(steps.assemble(app, "frag", r1, r2, wait_s=60))["assembly"]
    assert steps.qc_gate(app, path, SPECIES)["decision"] == "review"
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "refused"

    sha = file_sha256(path)
    app.store.record_override(sha, "proceed", "reviewer", "plasmid-rich isolate, checked")
    again = steps.qc_gate(app, path, SPECIES)                     # the gate runs again and still says review
    assert again["decision"] == "proceed" and again["gate_decision"] == "review"
    assert again["decided_by"] == "person:reviewer" and "plasmid-rich" in again["reason"]
    assert again["next"].startswith("Call annotate")
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "done"

    app.store.record_override(sha, "stop", "reviewer", "changed my mind")
    assert steps.qc_gate(app, path, SPECIES)["decision"] == "stop"
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "refused"

    app.store.record_override(sha, "clear", "", "")               # withdrawn: the gate's own decision counts
    back = steps.qc_gate(app, path, SPECIES)
    assert back["decision"] == "review" and "gate_decision" not in back
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "refused"


def test_override_is_for_the_exact_file(app, reads):
    r1, r2 = reads("frag", fragmented_lengths())
    path = run(steps.assemble(app, "frag", r1, r2, wait_s=60))["assembly"]
    app.store.record_override(file_sha256(path), "proceed", "reviewer", "checked")
    with open(path, "a") as handle:
        handle.write(">extra len=1000 cov=50.0 corr=0 sw=stub\n" + "ACGT" * 250 + "\n")
    assert steps.qc_gate(app, path, SPECIES)["decision"] == "review"       # another file now: no override
    assert run(steps.annotate(app, path, wait_s=60))["status"] == "refused"


def test_pipeline_annotates_after_an_override(app, reads):
    r1, r2 = reads("frag", fragmented_lengths())
    held = run_pipeline(app, sample_id="frag", r1=r1, r2=r2, species=SPECIES)
    assert held["outcome"] == "held:review" and held["annotated"] is False
    app.store.record_override(file_sha256(held["assembly"]), "proceed", "reviewer", "checked")
    done = run_pipeline(app, assembly=held["assembly"], species=SPECIES)
    assert done["outcome"] == "annotated" and done["annotated"] is True
    assert done["decision"] == "proceed" and done["gate_decision"] == "review"
    assert done["overruled_by"] == "person:reviewer"


def test_cli_run_then_override_then_run_annotates(home, reads, capsys):
    """The sequence that failed in the first demo."""
    r1, r2 = reads("frag", fragmented_lengths())
    code = cli.main(["run", "--sample", "frag", "--r1", r1, "--r2", r2, "--species", SPECIES])
    captured = capsys.readouterr()
    held = json.loads(captured.out)
    assert code == 0 and held["outcome"] == "held:review"
    assert "Result: NOT annotated, so there is no annotation folder" in captured.err
    assert "asmgate override" in captured.err and "decided by rules" in captured.err

    assembly = held["assembly"]
    assert cli.main(["override", assembly, "--decision", "proceed"]) == 2          # who and why are required
    assert "needs --by" in capsys.readouterr().err
    assert cli.main(["override", assembly, "--decision", "proceed", "--by", "Ahmed", "--reason", "demo"]) == 0
    said = capsys.readouterr().out
    assert "until you change it or clear it" in said and f"asmgate run --assembly {assembly}" in said

    code = cli.main(["run", "--assembly", assembly, "--species", SPECIES])
    captured = capsys.readouterr()
    done = json.loads(captured.out)
    assert code == 0 and done["outcome"] == "annotated" and done["gate_decision"] == "review"
    assert "Result: annotated" in captured.err and "person:Ahmed" in captured.err
    assert (home / "runs" / "frag" / "annotation").is_dir()

    assert cli.main(["gate", assembly, "--species", SPECIES]) == 0                 # 0 = may be annotated
    assert "has overruled the gate" in capsys.readouterr().err
    assert cli.main(["override", assembly, "--decision", "clear"]) == 0
    assert "Cleared" in capsys.readouterr().out
    assert cli.main(["gate", assembly, "--species", SPECIES]) == 3
