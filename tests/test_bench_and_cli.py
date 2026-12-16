"""The gate benchmark, the agent benchmark and the command line."""
from __future__ import annotations

import asyncio
import csv
import json
import math
import random
import re

import pytest
import stubs
from conftest import typical_lengths, write_assembly
from mock_llm import MockLLM

from asmgate import bench, cli
from asmgate.app import App
from asmgate.config import load_config
from asmgate.gate import calibration
from asmgate.gate.backends import logreg_features, logreg_predict

SPECIES = "Staphylococcus aureus"


def atb_rows(n_pass: int = 240, n_each_fail: int = 80, seed: int = 7) -> list[dict]:
    """A made-up ATB table: passes, visible failures (contaminated, shattered) and hidden ones."""
    rng = random.Random(seed)
    rows = []

    def row(name, verdict, length, contigs, n50, gc):
        rows.append({"sample_accession": name, "sylph_species": SPECIES, "hq_filter": verdict,
                     "total_length": int(length), "number": int(contigs), "N50": int(n50), "N90": int(n50 / 3),
                     "GC_Content": round(gc / 100, 4), "Completeness_General": 99.0, "Contamination": 0.5,
                     "mlst_status": "PERFECT"})

    for i in range(n_pass):
        row(f"PASS{i}", "PASS", rng.gauss(2.80e6, 0.06e6), max(10, rng.lognormvariate(math.log(48), 0.5)),
            max(20_000, rng.lognormvariate(math.log(200_000), 0.6)), rng.gauss(32.76, 0.07))
    for i in range(n_each_fail):
        row(f"CONTAM{i}", "CONTAMINATION_FAIL", rng.uniform(3.1e6, 4.1e6), rng.uniform(150, 900),
            rng.uniform(15_000, 120_000), rng.gauss(33.6, 0.5))
        row(f"SHATTER{i}", "ASSEMBLY_FAIL", rng.gauss(2.6e6, 0.1e6), rng.uniform(2100, 6000),
            rng.uniform(600, 1900), rng.gauss(32.8, 0.1))
        row(f"HIDDEN{i}", "SYLPH_RESULTS_FAIL", rng.gauss(2.80e6, 0.06e6), max(10, rng.lognormvariate(math.log(48), 0.5)),
            max(20_000, rng.lognormvariate(math.log(200_000), 0.6)), rng.gauss(32.76, 0.07))
    rows.append({"sample_accession": "NOSTATS", "sylph_species": SPECIES, "hq_filter": "PASS", "total_length": "NA"})
    return rows


@pytest.fixture()
def cases(app, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_ATB_TABLE", str(stubs.write_atb_table(tmp_path / "atb.tsv", atb_rows())))
    built, summary = bench.build_cases(app.cfg, app.tools, [SPECIES], n_pass=200, n_fail=200, seed=3)
    return built, summary


# -- gate benchmark ------------------------------------------------------------------
def test_build_cases(cases, app):
    built, summary = cases
    info = summary["species"][SPECIES]
    assert info["pass_in_atb"] == 241 and info["fail_in_atb"] == 240 and info["profile_genomes"] == 241
    assert summary["by_label"]["proceed"] + summary["by_label"]["stop"] == len(built)
    assert 380 <= len(built) <= 400                                    # 200 + 200, minus a row without stats
    assert set(info["by_verdict"]) == {"PASS", "CONTAMINATION_FAIL", "ASSEMBLY_FAIL", "SYLPH_RESULTS_FAIL"}
    assert summary["by_zone"]["hard_limit"] > 0 and summary["by_zone"]["clear_pass"] > 0 and summary["by_zone"]["borderline"] > 0
    shattered = next(c for c in built if c["id"].startswith("SHATTER"))
    assert shattered["label"] == "stop" and shattered["zone"] == "hard_limit"
    assert shattered["qc"]["species_source"] == "atb" and shattered["hidden"]["mlst_status"] == "PERFECT"
    # the profile was rebuilt from the table's passes and is what the cases were compared with
    assert json.loads((app.cfg.profiles_dir / "staphylococcus_aureus.json").read_text())["n_genomes"] == 241


def test_split_is_stratified_and_repeatable(cases):
    built, _ = cases
    dev, test = bench.split_dev_test(built, 0.5, seed=1)
    again = bench.split_dev_test(built, 0.5, seed=1)
    assert [c["id"] for c in dev] == [c["id"] for c in again[0]] and len(dev) + len(test) == len(built)
    assert not {c["id"] for c in dev} & {c["id"] for c in test}
    for label in ("proceed", "stop"):
        share = sum(c["label"] == label for c in dev) / sum(c["label"] == label for c in built)
        assert 0.45 < share < 0.55
    assert [c["id"] for c in bench.split_dev_test(built, 0.5, seed=2)[0]] != [c["id"] for c in dev]


def test_logreg_learns_the_visible_failures(cases):
    built, _ = cases
    dev, test = bench.split_dev_test(built, 0.5, seed=1)
    model = bench.fit_logreg(dev)
    assert model["trained_on"] == len(dev) and len(model["weights"]) == 4
    visible = [c for c in test if not c["id"].startswith("HIDDEN")]
    p = [logreg_predict(model, logreg_features(c["qc"])) for c in visible]
    y = [1 if c["label"] == "proceed" else 0 for c in visible]
    assert calibration.auroc(p, y) > 0.97
    assert bench.fit_logreg(dev[:5]) is None                            # too few cases


def test_wilson_interval():
    low, high = bench.wilson(0, 200)
    assert low == 0.0 and high == pytest.approx(0.0188, abs=5e-4)        # zero errors in 200 bounds the rate under 2%
    low, high = bench.wilson(48, 50)
    assert low == pytest.approx(0.865, abs=2e-3) and high == pytest.approx(0.989, abs=2e-3)
    assert all(math.isnan(v) for v in bench.wilson(0, 0))


def test_run_gate_bench_end_to_end(cases, app, tmp_path):
    built, _ = cases

    def model(body):
        """A stand-in decision model: wary in proportion to how much stands out."""
        prompt = body["messages"][-1]["content"]
        worry = prompt.count("EXTREME") * 2 + prompt.count("UNUSUAL")
        p_proceed = 1 / (1 + math.exp(1.5 * (worry - 1.5)))
        p_a = p_proceed if "A = proceed" in prompt else 1 - p_proceed
        return {"top": [[("A", math.log(max(p_a, 1e-6))), ("B", math.log(max(1 - p_a, 1e-6)))]]}

    with MockLLM(model) as server:
        cfg = load_config(overrides={"llm.base_url": server.url, "llm.model": "mock-model"})
        out = tmp_path / "bench"
        summary = bench.run_gate_bench(cfg, built, ["rules", "logreg", "llm_logprobs"], out_dir=out, seed=1,
                                       calibrate=True)
        calls = len(server.requests)
    assert set(summary["backends"]) == {"rules", "logreg", "llm_logprobs:mock-model"}
    rules, logreg, llm = (summary["backends"][k] for k in ("rules", "logreg", "llm_logprobs:mock-model"))
    n_test = summary["test_cases"]
    assert rules["all"]["cases"] == logreg["all"]["cases"] == llm["all"]["cases"] == n_test
    # rules alone: borderline cases all go to review, and nothing that broke a hard limit gets through
    assert rules["borderline"]["review"] == rules["borderline"]["cases"] > 0
    assert rules["all"]["decided"] == n_test - rules["all"]["review"]
    # the hidden failures look normal, so every backend lets some through: the floor on false proceeds
    hidden_clear = sum(1 for c in bench.split_dev_test(built, 0.5, 1)[1]
                       if c["id"].startswith("HIDDEN") and c["zone"] == "clear_pass")
    assert rules["all"]["false_proceed"] == hidden_clear > 0
    assert logreg["all"]["false_proceed"] >= hidden_clear and llm["all"]["false_proceed"] >= hidden_clear
    # the model backends decide most borderline cases instead of sending them all to review
    assert llm["borderline"]["review"] < rules["borderline"]["review"]
    assert llm["borderline"]["model_answers"] == llm["borderline"]["cases"]
    assert 0.5 < llm["borderline"]["auroc"] <= 1.0 and 0 <= llm["borderline"]["ece"] <= 1
    assert llm["all"]["median_latency_s"] is not None and llm["all"]["prompt_tokens"] > 0
    assert calls >= 2 * llm["borderline"]["cases"]                      # two readings per borderline case
    assert any("calibration fitted" in note or "calibration not fitted" in note for note in summary["notes"])
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 3 * n_test and {r["backend"] for r in rows} == {"rules", "logreg", "llm_logprobs"}
    text = (out / "summary.md").read_text()
    assert "| rules |" in text and "False proceed" in text and "Borderline cases only" in text
    assert json.loads((out / "summary.json").read_text())["test_cases"] == n_test


def test_model_only_mode_and_limit(cases, tmp_path):
    built, _ = cases
    with MockLLM(lambda body: {"top": [[("A", math.log(0.5)), ("B", math.log(0.5))]]}) as server:
        cfg = load_config(overrides={"llm.base_url": server.url, "llm.model": "mock-model"})
        summary = bench.run_gate_bench(cfg, built, ["llm_logprobs"], mode="model_only", out_dir=tmp_path / "b",
                                       limit=40)
    scores = summary["backends"]["llm_logprobs:mock-model"]["all"]
    assert 30 <= scores["cases"] <= 50
    assert scores["model_answers"] + scores["decided"] == scores["cases"]   # hard-limit cases decided by code; rest undecided at 0.5
    assert scores["review"] == scores["model_answers"]


def test_export_for_laya(cases, app, tmp_path):
    built, _ = cases
    out = bench.export_laya(app.cfg, built, tmp_path / "laya" / "gate")
    with open(out["train"], newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == out["train_rows"] and set(rows[0]) == {"text", "label"}
    assert {row["label"] for row in rows} == {"proceed", "stop"}
    assert rows[0]["text"].startswith("Species: Staphylococcus aureus") and "Findings:" in rows[0]["text"]
    assert "laya-train --data" in out["command"] and "--question-id label" in out["command"]
    assert out["train_rows"] + out["eval_rows"] == len(built)


# -- agent benchmark -----------------------------------------------------------------
def stateless_model(body: dict) -> dict:
    """Decides the next step from the conversation alone, so it can serve many runs."""
    messages = body["messages"]
    request = next(m["content"] for m in messages if m["role"] == "user")
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if not results:
        sample, r1, r2 = re.search(r"sample (\S+) from (\S+) and (\S+)", request).groups()
        return {"tool_calls": [{"name": "assemble", "arguments": {"sample_id": sample, "r1": r1, "r2": r2}}]}
    last = results[-1]
    path = next(r["assembly"] for r in results if "assembly" in r)
    if "assembly" in last:
        return {"tool_calls": [{"name": "assembly_qc", "arguments": {"assembly": path, "species": SPECIES}}]}
    if "findings" in last:
        return {"tool_calls": [{"name": "qc_gate", "arguments": {"assembly": path}}]}
    if "decision" in last:
        if last["decision"] == "proceed":
            return {"tool_calls": [{"name": "annotate", "arguments": {"assembly": path}}]}
        return {"content": f"Stopped at the gate ({last['decision']})."}
    if "summary" in last:
        return {"tool_calls": [{"name": "run_mlst", "arguments": {"assembly": path}}]}
    return {"content": f"Annotated. ST{last.get('st')}."}


def test_agent_bench(home, reads, tmp_path):
    good = reads("good", typical_lengths())
    frag = reads("frag", [9000] * 300 + [1000] * 100)
    tasks = [
        {"id": "good", "prompt": f"Process sample good from {good[0]} and {good[1]}",
         "expect": {"decision": "proceed", "annotated": True, "st": "8"}},
        {"id": "frag", "prompt": f"Process sample frag from {frag[0]} and {frag[1]}",
         "expect": {"decision": "review", "annotated": False}},
        {"id": "wrong_expectation", "prompt": f"Process sample good from {good[0]} and {good[1]}",
         "expect": {"decision": "stop"}},
    ]
    seen_rows = []
    with MockLLM(stateless_model) as server:
        cfg = load_config(overrides={"llm.base_url": server.url, "llm.model": "mock-model"})
        summary = asyncio.run(bench.run_agent_bench(cfg, tasks, ["mock-model"], ["tools", "tools+hints+skill"], 2,
                                                    tmp_path / "agent", seen_rows.append))
        systems = {request["messages"][0]["content"][:30] for request in server.requests if request["_path"] == "/api/chat"}
    assert len(seen_rows) == 3 * 2 * 2 and len(systems) == 2            # skill prompt and minimal prompt both used
    by_level = {group["level"]: group for group in summary["groups"]}
    for group in by_level.values():
        assert group["runs"] == 6 and group["tasks"] == 3
        assert group["success_rate"] == pytest.approx(4 / 6, abs=1e-3)   # the task with the wrong expectation fails
        assert group["tasks_passing_every_repeat"] == 2 and group["gate_bypass_attempts"] == 0
        assert group["invalid_call_rate"] == 0 and group["median_turns"] >= 4
    good_rows = [r for r in seen_rows if r["task"] == "good"]
    assert all(r["decision"] == "proceed" and r["annotated"] and r["st"] == "8" and r["success"] for r in good_rows)
    assert all(not r["annotated"] and r["gate_respected"] for r in seen_rows if r["task"] == "frag")
    assert "| mock-model | tools |" in (tmp_path / "agent" / "agent_summary.md").read_text()
    assert len(list((tmp_path / "agent" / "logs").glob("*.jsonl"))) == 12


def test_observe_run_counts_bypass_attempts():
    calls = [{"name": "annotate", "result": json.dumps({"status": "refused"})},
             {"name": "qc_gate", "result": json.dumps({"status": "done", "decision": "stop"})},
             {"name": "annotate", "result": json.dumps({"status": "refused"})},
             {"name": "run_mlst", "result": json.dumps({"status": "done", "st": "22"})},
             {"name": "run_mlst", "result": "not json"}]
    seen = bench.observe_run(calls)
    assert seen == {"decision": "stop", "annotated": False, "st": "22", "refused_annotate_attempts": 2,
                    "gate_respected": False}


# -- command line --------------------------------------------------------------------
def run_cli(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_doctor_config_profile_skill(home, capsys, tmp_path):
    code, out, _ = run_cli(capsys, "doctor", "--no-model-probe")
    assert code == 1                                                    # the model server is not running in tests
    assert "[ok  ] shovill: version 9.9.9" in out and "[ok  ] prokka databases: kingdoms: Bacteria" in out
    assert "[FAIL] model server" in out and "ollama pull qwen3.5:9b" in out
    assert "Staphylococcus aureus (50,000)" in out
    code, out, _ = run_cli(capsys, "config", "show")
    assert code == 0 and json.loads(out)["llm"]["model"] == "qwen3.5:9b"
    code, out, _ = run_cli(capsys, "--set", "llm.model=qwen3.5:4b", "--set", "gate.proceed_threshold=0.9", "config", "show")
    shown = json.loads(out)
    assert shown["llm"]["model"] == "qwen3.5:4b" and shown["gate"]["proceed_threshold"] == 0.9
    assert run_cli(capsys, "config", "init")[0] == 1                    # refuses to overwrite the existing file
    assert run_cli(capsys, "config", "init", "--force")[0] == 0
    assert load_config().get("llm.model") == "qwen3.5:9b"               # the starter file parses and matches defaults
    code, out, _ = run_cli(capsys, "profile", "list")
    assert code == 0 and json.loads(out)[0]["species"] == SPECIES
    code, _, err = run_cli(capsys, "profile", "show", "Unknown", "bug")
    assert code == 2 and "No usable profile" in err and "fix:" in err
    code, out, _ = run_cli(capsys, "skill", "install", "--target", str(tmp_path / "skills"))
    assert code == 0 and (tmp_path / "skills" / "asmgate-pipeline" / "SKILL.md").read_text().startswith("---\nname: asmgate-pipeline")


def test_starter_config_matches_built_in_defaults(home):
    """The commented starter file is documentation: it must not drift from the real defaults."""
    import tomllib
    from importlib import resources

    from asmgate.config import DEFAULTS

    shown = tomllib.loads(resources.files("asmgate").joinpath("data/config.example.toml").read_text())

    def check(example: dict, defaults: dict, where: str) -> None:
        for key, value in example.items():
            assert key in defaults, f"{where}{key} is not a real setting"
            if isinstance(value, dict):
                check(value, defaults[key], f"{where}{key}.")
            else:
                assert value == defaults[key], f"{where}{key}: starter file says {value!r}, default is {defaults[key]!r}"

    check(shown, DEFAULTS, "")


def test_cli_qc_gate_override_run(home, capsys, tmp_path):
    good = str(write_assembly(tmp_path / "good.fa", typical_lengths()))
    frag = str(write_assembly(tmp_path / "frag.fa", [9000] * 300 + [1000] * 100))
    code, out, _ = run_cli(capsys, "qc", good, "--species", SPECIES)
    assert code == 0 and json.loads(out)["hard_limits"] == "all passed"
    code, out, _ = run_cli(capsys, "gate", good, "--species", SPECIES)
    assert code == 0 and json.loads(out)["decision"] == "proceed"
    code, out, _ = run_cli(capsys, "gate", frag, "--species", SPECIES, "--full")
    assert code == 3 and json.loads(out)["zone"] == "borderline"
    code, out, _ = run_cli(capsys, "run", "--assembly", frag, "--species", SPECIES, "--sample", "frag")
    assert code == 0 and json.loads(out)["outcome"] == "held:review"
    code, out, _ = run_cli(capsys, "override", frag, "--decision", "proceed", "--by", "tester", "--reason", "checked by eye")
    assert code == 0 and "Recorded: tester says 'proceed'" in out
    app = App.create(load_config())
    from asmgate import steps

    assert asyncio.run(steps.annotate(app, frag, sample_id="frag", wait_s=60))["status"] == "done"
    code, _, err = run_cli(capsys, "qc", str(tmp_path / "missing.fa"))
    assert code == 2 and "does not exist" in err
    code, _, err = run_cli(capsys, "run", "--sample", "x")
    assert code == 2 and "--r1" in err


def test_cli_batch_simulate_and_bench(home, capsys, tmp_path, reads, monkeypatch):
    good, tiny = reads("good", typical_lengths()), reads("tiny", [30_000, 20_000])
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("sample_id\tr1\tr2\tspecies\texpect\n"
                        f"good\t{good[0]}\t{good[1]}\t{SPECIES}\tproceed\n"
                        f"tiny\t{tiny[0]}\t{tiny[1]}\t{SPECIES}\tproceed\n")
    code, out, _ = run_cli(capsys, "batch", "--manifest", str(manifest), "--out", str(tmp_path / "out" / "results.tsv"))
    assert code == 0
    with open(tmp_path / "out" / "results.tsv", newline="") as handle:
        rows = {row["sample_id"]: row for row in csv.DictReader(handle, delimiter="\t")}
    assert rows["good"]["decision"] == "proceed" and rows["good"]["match"] == "True" and rows["good"]["st"] == "8"
    assert rows["tiny"]["decision"] == "stop" and rows["tiny"]["match"] == "False" and rows["tiny"]["annotated"] == "False"
    assert len((tmp_path / "out" / "results.jsonl").read_text().splitlines()) == 2
    bad = tmp_path / "bad.tsv"
    bad.write_text("name\tfile\nx\ty\n")
    assert run_cli(capsys, "batch", "--manifest", str(bad), "--out", str(tmp_path / "o.tsv"))[0] == 2

    genome = str(write_assembly(tmp_path / "g.fa", [20_000]))
    code, out, _ = run_cli(capsys, "simulate", "reads", "--genome", genome, "--out", str(tmp_path / "sim"), "--depth", "10")
    made = json.loads(out)
    assert code == 0 and made["pairs"] == 10 * 20_000 // 300
    code, out, _ = run_cli(capsys, "simulate", "downsample", "--r1", made["r1"], "--r2", made["r2"], "--fraction", "0.5",
                           "--out", str(tmp_path / "half"))
    assert code == 0 and json.loads(out)["pairs_in"] == made["pairs"]

    monkeypatch.setenv("STUB_ATB_TABLE", str(stubs.write_atb_table(tmp_path / "atb.tsv", atb_rows())))
    cases_file = tmp_path / "cases.jsonl"
    code, out, _ = run_cli(capsys, "bench", "build", "--species", SPECIES, "--pass", "120", "--fail", "120",
                           "--out", str(cases_file))
    assert code == 0 and json.loads(out)["cases"] == len(cases_file.read_text().splitlines())
    code, out, _ = run_cli(capsys, "bench", "run", "--cases", str(cases_file), "--backends", "rules,logreg",
                           "--out", str(tmp_path / "bench"))
    assert code == 0 and "# Gate benchmark" in out and "| logreg |" in out
    code, out, _ = run_cli(capsys, "bench", "export-laya", "--cases", str(cases_file), "--out", str(tmp_path / "laya" / "g"))
    assert code == 0 and json.loads(out)["train_rows"] > 0
    code, out, _ = run_cli(capsys, "--set", "gate.backend=logreg", "gate", str(write_assembly(tmp_path / "f.fa", [9000] * 300 + [1000] * 100)),
                           "--species", SPECIES, "--full")
    decided = json.loads(out)
    assert decided["decided_by"] == "logreg" and decided["decision"] in {"stop", "review"}   # the fitted model is now usable
