"""The `asmgate` command."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import shlex
import shutil
import sys
import time
from importlib import resources
from pathlib import Path

from . import __version__, bench, doctor, profiles, simulate, steps
from . import gate as gate_mod
from . import qc as qc_mod
from .agent import run_agent
from .app import App
from .config import load_config
from .fasta import file_sha256
from .pipeline import run_pipeline
from .store import OVERRIDE_CLEAR
from .tools import UserError


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False))


def _overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise UserError(f"--set expects key=value, got '{pair}'.")
        key, raw = pair.split("=", 1)
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def _app(args) -> App:
    return App.create(load_config(args.config, _overrides(args.set)))


# -- commands ------------------------------------------------------------------------
def cmd_doctor(args) -> int:
    cfg = load_config(args.config, _overrides(args.set))
    checks = doctor.run_checks(cfg, probe_model=not args.no_model_probe)
    print(doctor.render(checks))
    return 1 if any(check["ok"] is False for check in checks) else 0


def cmd_serve(args) -> int:
    from .server import build_server  # noqa: PLC0415 - keeps `asmgate --help` fast

    build_server(_app(args)).run(transport="stdio")
    return 0


def cmd_config(args) -> int:
    cfg = load_config(args.config, _overrides(args.set))
    if args.action == "show":
        _print({"source": cfg.source or "built-in defaults", "home": str(cfg.home), **cfg.data})
        return 0
    target = cfg.home / "config.toml"
    if target.exists() and not args.force:
        print(f"{target} already exists (use --force to replace it).")
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(resources.files("asmgate").joinpath("data/config.example.toml").read_text(encoding="utf-8"))
    print(f"Wrote {target}")
    return 0


def cmd_profile(args) -> int:
    app = _app(args)
    if args.action == "list":
        _print(profiles.list_profiles(app.cfg))
        return 0
    if args.action == "show":
        profile = profiles.load_profile(app.cfg, " ".join(args.species))
        if profile is None:
            raise UserError(f"No usable profile for '{' '.join(args.species)}'.",
                            "Build it: asmgate profile build \"Genus species\"")
        _print(profile)
        return 0
    if not args.species:
        raise UserError("Give at least one species, e.g. asmgate profile build \"Staphylococcus aureus\"")
    for species in args.species:
        started = time.time()
        profile = profiles.build_profile(app.cfg, app.tools, species)
        length = profile["metrics"]["total_length"]["q"]
        print(f"{species}: {profile['n_genomes']:,} high-quality genomes, median length "
              f"{length[profile['quantiles'].index(50)] / 1e6:.2f} Mb ({time.time() - started:.1f}s)")
    return 0


def cmd_qc(args) -> int:
    app = _app(args)
    path = steps.input_file(args.assembly, steps._FASTA_SUFFIXES, "assembly FASTA")
    record = qc_mod.run_qc(app, path, args.species or "")
    _print(record if args.full else qc_mod.brief(record))
    return 0


def cmd_gate(args) -> int:
    app = _app(args)
    path = steps.input_file(args.assembly, steps._FASTA_SUFFIXES, "assembly FASTA")
    record = qc_mod.run_qc(app, path, args.species or "")
    decision = gate_mod.run_gate(app, record, backend=args.backend, mode=args.mode)
    _print(decision if args.full else gate_mod.brief(decision))
    override = app.store.latest_override(record["sha256"])
    if override:
        print(f"Note: a person ({override['who'] or 'unknown'}) has overruled the gate for this file: "
              f"'{override['decision']}' is what counts ({override['reason'] or 'no reason given'}).", file=sys.stderr)
        return 0 if override["decision"] == "proceed" else 3
    return 0 if decision["decision"] == "proceed" else 3


def cmd_override(args) -> int:
    app = _app(args)
    path = steps.input_file(args.assembly, steps._FASTA_SUFFIXES, "assembly FASTA")
    sha256 = file_sha256(path)
    if args.decision == OVERRIDE_CLEAR:
        app.store.record_override(sha256, OVERRIDE_CLEAR, args.by or "", args.reason or "")
        print(f"Cleared: no override is in force for {path.name} ({sha256[:12]}). The gate's own decision counts again.")
        return 0
    if not args.by or not args.reason:
        raise UserError("An override needs --by (who is deciding) and --reason.",
                        "Example: asmgate override FILE --decision proceed --by your-name --reason \"checked the contigs\"")
    app.store.record_override(sha256, args.decision, args.by, args.reason)
    print(f"Recorded: {args.by} says '{args.decision}' for {path.name} ({sha256[:12]}): {args.reason}")
    print("This stands for this exact file, whatever the gate says, until you change it or clear it "
          "(--decision clear).")
    if args.decision == "proceed":
        species = (app.store.latest_qc(sha256) or {}).get("species") or ""
        print(f"Annotate it now with:  asmgate run --assembly {shlex.quote(str(path))}"
              + (f" --species {shlex.quote(species)}" if species else ""))
    return 0


def cmd_run(args) -> int:
    app = _app(args)
    if not args.assembly and not (args.sample and args.r1 and args.r2):
        raise UserError("Give --sample, --r1 and --r2, or an existing --assembly.")

    def show(name: str, result: dict) -> None:
        line = result.get("decision") or result.get("status")
        if name == "qc_gate" and result.get("decided_by"):
            line = f"{line} (decided by {result['decided_by']})"
        print(f"  {name}: {line}" + (f" ({result.get('seconds')}s)" if result.get("seconds") else ""), file=sys.stderr)

    out = run_pipeline(app, sample_id=args.sample or "", r1=args.r1 or "", r2=args.r2 or "",
                       assembly=args.assembly or "", species=args.species or "", assembler=args.assembler or "",
                       do_mlst=not args.no_mlst, on_step=show)
    _print(out)
    print(_plain_outcome(out), file=sys.stderr)
    return 0 if out["outcome"] != "failed" else 1


def _plain_outcome(out: dict) -> str:
    """The last lines of `asmgate run`: what happened and what a person can do about it."""
    gate = out.get("qc_gate") or {}
    if out.get("outcome") == "annotated":
        return (f"\nResult: annotated (gate decision '{out.get('decision')}', decided by {gate.get('decided_by')}).\n"
                f"Files: {(out.get('annotate') or {}).get('outdir', '')}")
    if str(out.get("outcome", "")).startswith("held:"):
        return (f"\nResult: NOT annotated, so there is no annotation folder for this sample.\n"
                f"Decision '{out.get('decision')}', decided by {gate.get('decided_by')}: {gate.get('reason')}\n"
                f"See every finding:  asmgate qc {shlex.quote(str(out.get('assembly', '')))}"
                + (f" --species {shlex.quote(out['species_given'])}" if out.get("species_given") else "") + "\n"
                f"A person can overrule the gate for this one file:\n"
                f"  asmgate override {shlex.quote(str(out.get('assembly', '')))} --decision proceed "
                f"--by YOUR-NAME --reason \"why\"")
    step = out.get("failed_step") or "?"
    detail = out.get(step) or {}
    return (f"\nResult: failed at {step}: {detail.get('error', 'see above')}"
            + (f"\nFix: {detail['fix']}" if detail.get("fix") else ""))


def cmd_batch(args) -> int:
    app = _app(args)
    with open(args.manifest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows or not {"sample_id", "r1", "r2"} <= set(rows[0]):
        raise UserError("The manifest needs a header line with at least: sample_id, r1, r2 (tab-separated).",
                        "Optional columns: species, expect (proceed / stop / review).")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "species", "outcome", "decision", "decided_by", "annotated", "st", "expect", "match",
              "seconds", "reason"]
    with open(out_path, "w", newline="", encoding="utf-8") as handle, \
            open(out_path.with_suffix(".jsonl"), "w", encoding="utf-8") as detail:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            print(f"{row['sample_id']} ...", file=sys.stderr)
            out = run_pipeline(app, sample_id=row["sample_id"], r1=row["r1"], r2=row["r2"],
                               species=(row.get("species") or "").strip(), assembler=args.assembler or "")
            detail.write(json.dumps(out) + "\n")
            detail.flush()
            gate_result = out.get("qc_gate") or {}
            expect = (row.get("expect") or "").strip()
            writer.writerow({"sample_id": row["sample_id"], "species": (row.get("species") or "").strip(),
                             "outcome": out["outcome"], "decision": out.get("decision", ""),
                             "decided_by": gate_result.get("decided_by", ""), "annotated": out["annotated"],
                             "st": (out.get("run_mlst") or {}).get("st") or "", "expect": expect,
                             "match": "" if not expect else str(out.get("decision") == expect),
                             "seconds": out.get("seconds"), "reason": gate_result.get("reason", "")})
            handle.flush()
    print(f"Wrote {out_path} and {out_path.with_suffix('.jsonl')}")
    return 0


def cmd_agent(args) -> int:
    cfg = load_config(args.config, _overrides(args.set))
    cfg.ensure_dirs()
    log_path = Path(args.log) if args.log else cfg.home / "logs" / f"agent-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"

    def show(kind: str, payload: dict) -> None:
        if kind == "tool":
            status = "ok" if payload["ok"] else "problem"
            print(f"  [{payload['name']}] {status}, {payload['seconds']}s", file=sys.stderr)
            if args.verbose:
                print(f"      args: {json.dumps(payload['arguments'])}\n      result: {payload['result'][:600]}", file=sys.stderr)
        elif kind == "meta" and payload.get("tools"):
            print(f"model {payload['model']}; tools: {', '.join(payload['tools'])}", file=sys.stderr)
        elif kind == "meta" and payload.get("note"):
            print(f"  note: {payload['note']}", file=sys.stderr)

    result = asyncio.run(run_agent(args.request, cfg, model=args.model, use_skill=False if args.no_skill else None,
                                   log_path=log_path, on_event=show))
    if result.final:
        print(result.final)
    if result.error:
        print(f"\nStopped: {result.stopped}: {result.error}", file=sys.stderr)
    if result.unverified_numbers:
        print(f"\nCheck: these numbers in the answer are not in any tool result: "
              f"{', '.join(result.unverified_numbers)}", file=sys.stderr)
    print(f"\n{result.turns} model turns, {len(result.calls)} tool calls, {result.prompt_tokens} prompt tokens, "
          f"model {result.llm_seconds}s, tools {result.tool_seconds}s. Log: {log_path}", file=sys.stderr)
    return 0 if result.stopped == "answer" else 1


def cmd_simulate(args) -> int:
    if args.action == "reads":
        _print(simulate.simulate_reads(args.genome, args.out, depth=args.depth, read_len=args.read_length,
                                       error_rate=args.error_rate, seed=args.seed))
    elif args.action == "downsample":
        _print(simulate.downsample(args.r1, args.r2, args.out, args.fraction, seed=args.seed))
    else:
        _print(simulate.mix(args.r1, args.r2, args.contaminant_r1, args.contaminant_r2, args.out, args.fraction,
                            seed=args.seed))
    return 0


def cmd_bench(args) -> int:
    app = _app(args)
    if args.action == "build":
        cases, summary = bench.build_cases(app.cfg, app.tools, args.species, args.n_pass, args.n_fail, seed=args.seed)
        bench.save_cases(Path(args.out), cases)
        _print(summary)
        print(f"Wrote {len(cases)} cases to {args.out}", file=sys.stderr)
        return 0
    if args.action == "run":
        cases = bench.load_cases(Path(args.cases))

        def progress(backend: str, done: int, total: int) -> None:
            if done == total or done % 25 == 0:
                print(f"  {backend}: {done}/{total}", file=sys.stderr)

        summary = bench.run_gate_bench(app.cfg, cases, [b.strip() for b in args.backends.split(",") if b.strip()],
                                       mode=args.mode, dev_frac=args.dev_frac, seed=args.seed, out_dir=Path(args.out),
                                       calibrate=args.calibrate, limit=args.limit, progress=progress)
        print(bench.render_markdown(summary))
        print(f"Wrote {args.out}/summary.md, summary.json and results.jsonl", file=sys.stderr)
        return 0
    if args.action == "export-laya":
        _print(bench.export_laya(app.cfg, bench.load_cases(Path(args.cases)), Path(args.out), dev_frac=args.dev_frac,
                                 seed=args.seed))
        return 0
    with open(args.tasks, encoding="utf-8") as handle:
        tasks = [json.loads(line) for line in handle if line.strip()]
    models = [m.strip() for m in (args.models or str(app.cfg.get("llm.model"))).split(",") if m.strip()]
    levels = [level.strip() for level in args.levels.split(",") if level.strip()]

    def show(row: dict) -> None:
        print(f"  {row['task']} | {row['model']} | {row['level']} | r{row['repeat']}: "
              f"{'pass' if row['success'] else 'FAIL'} ({row['stopped']}, decision {row['decision']})", file=sys.stderr)

    summary = asyncio.run(bench.run_agent_bench(app.cfg, tasks, models, levels, args.repeats, Path(args.out), show))
    print(bench.render_agent_markdown(summary))
    return 0


def cmd_skill(args) -> int:
    target = Path(args.target).expanduser() / "asmgate-pipeline"
    target.mkdir(parents=True, exist_ok=True)
    with resources.as_file(resources.files("asmgate").joinpath("data/SKILL.md")) as source:
        shutil.copyfile(source, target / "SKILL.md")
    print(f"Wrote {target / 'SKILL.md'}")
    return 0


# -- argument parsing ----------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="asmgate", description="Assembly -> quality gate -> annotation, "
                                     "as MCP tools for small local models, with a benchmark.")
    parser.add_argument("--version", action="version", version=f"asmgate {__version__}")
    parser.add_argument("--config", help="config file (default: $ASMGATE_CONFIG or <home>/config.toml)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override one setting, e.g. --set gate.backend=llm_direct (repeatable)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check the installation and say how to fix what is missing")
    p.add_argument("--no-model-probe", action="store_true", help="do not send test prompts to the model")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("serve", help="run the MCP server on stdio (same as asmgate-mcp)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("config", help="show the settings in effect, or write a starter config file")
    p.add_argument("action", choices=["show", "init"])
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("profile", help="species profiles built from AllTheBacteria")
    p.add_argument("action", choices=["build", "list", "show"])
    p.add_argument("species", nargs="*", help="species names, each quoted: \"Staphylococcus aureus\"")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("qc", help="measure one assembly and compare it with its species profile")
    p.add_argument("assembly")
    p.add_argument("--species", default="")
    p.add_argument("--full", action="store_true", help="print the full record")
    p.set_defaults(func=cmd_qc)

    p = sub.add_parser("gate", help="decide proceed / stop / review for one assembly (exit code 0 only on proceed)")
    p.add_argument("assembly")
    p.add_argument("--species", default="")
    p.add_argument("--backend", help="override gate.backend for this call")
    p.add_argument("--mode", choices=["rules_then_model", "rules_only", "model_only"])
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("override", help="a person overrules the gate for one assembly file")
    p.add_argument("assembly")
    p.add_argument("--decision", required=True, choices=["proceed", "stop", OVERRIDE_CLEAR],
                   help="proceed / stop: what counts for this file from now on; clear: withdraw the override")
    p.add_argument("--by", help="who is making the call (needed for proceed and stop)")
    p.add_argument("--reason", help="why (needed for proceed and stop)")
    p.set_defaults(func=cmd_override)

    p = sub.add_parser("run", help="run the whole pipeline for one sample without a language model driving it")
    p.add_argument("--sample")
    p.add_argument("--r1")
    p.add_argument("--r2")
    p.add_argument("--assembly", help="start from an existing assembly instead of reads")
    p.add_argument("--species", default="")
    p.add_argument("--assembler", choices=list(steps.ASSEMBLERS))
    p.add_argument("--no-mlst", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("batch", help="run the pipeline for every row of a tab-separated manifest")
    p.add_argument("--manifest", required=True, help="columns: sample_id, r1, r2 [, species, expect]")
    p.add_argument("--out", required=True, help="results table (.tsv); a .jsonl with full detail is written beside it")
    p.add_argument("--assembler", choices=list(steps.ASSEMBLERS))
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("agent", help="let the local model run the tools for a request in plain language")
    p.add_argument("request")
    p.add_argument("--model", help="override llm.model for this run")
    p.add_argument("--no-skill", action="store_true", help="do not give the model the pipeline skill")
    p.add_argument("--log", help="where to write the run log (JSON lines)")
    p.add_argument("--verbose", "-v", action="store_true", help="show tool arguments and results as they happen")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("simulate", help="make read sets with a known problem")
    ssub = p.add_subparsers(dest="action", required=True)
    q = ssub.add_parser("reads", help="idealised paired-end reads from a FASTA")
    q.add_argument("--genome", required=True)
    q.add_argument("--out", required=True, help="output prefix; writes <prefix>_R1.fastq.gz and _R2")
    q.add_argument("--depth", type=float, default=40.0)
    q.add_argument("--read-length", type=int, default=150)
    q.add_argument("--error-rate", type=float, default=0.002)
    q.add_argument("--seed", type=int, default=1)
    q = ssub.add_parser("downsample", help="keep a fraction of the read pairs")
    q.add_argument("--r1", required=True)
    q.add_argument("--r2", required=True)
    q.add_argument("--fraction", type=float, required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, default=1)
    q = ssub.add_parser("mix", help="replace a fraction of the reads with another organism's")
    q.add_argument("--r1", required=True)
    q.add_argument("--r2", required=True)
    q.add_argument("--contaminant-r1", required=True)
    q.add_argument("--contaminant-r2", required=True)
    q.add_argument("--fraction", type=float, required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("bench", help="benchmarks for the gate and for the agent")
    bsub = p.add_subparsers(dest="action", required=True)
    q = bsub.add_parser("build", help="sample labelled cases from AllTheBacteria")
    q.add_argument("--species", nargs="+", required=True)
    q.add_argument("--pass", dest="n_pass", type=int, default=300, help="high-quality genomes per species")
    q.add_argument("--fail", dest="n_fail", type=int, default=300, help="failed genomes per species")
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, default=1)
    q = bsub.add_parser("run", help="score gate backends on the cases")
    q.add_argument("--cases", required=True)
    q.add_argument("--backends", default="rules,logreg,llm_logprobs,llm_direct")
    q.add_argument("--mode", choices=["rules_then_model", "model_only"], default="rules_then_model")
    q.add_argument("--out", required=True)
    q.add_argument("--dev-frac", type=float, default=0.5)
    q.add_argument("--calibrate", action="store_true", help="fit confidence calibration on the development half")
    q.add_argument("--limit", type=int, help="use at most this many test cases")
    q.add_argument("--seed", type=int, default=1)
    q = bsub.add_parser("export-laya", help="write CSVs for fine-tuning Laya with laya-train")
    q.add_argument("--cases", required=True)
    q.add_argument("--out", required=True, help="output prefix")
    q.add_argument("--dev-frac", type=float, default=0.5)
    q.add_argument("--seed", type=int, default=1)
    q = bsub.add_parser("agent", help="run tasks across models and tool levels")
    q.add_argument("--tasks", required=True, help="JSON lines: {id, prompt, expect: {decision, annotated, st}}")
    q.add_argument("--models", help="comma-separated model names (default: llm.model)")
    q.add_argument("--levels", default="tools,tools+hints,tools+hints+skill")
    q.add_argument("--repeats", type=int, default=3)
    q.add_argument("--out", required=True)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("skill", help="copy the pipeline skill to a skills folder (for Claude Code and similar)")
    p.add_argument("action", choices=["install"])
    p.add_argument("--target", default=".claude/skills")
    p.set_defaults(func=cmd_skill)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except UserError as err:
        print(f"error: {err.message}", file=sys.stderr)
        if err.fix:
            print(f"fix:   {err.fix}", file=sys.stderr)
        return 2
    except FileNotFoundError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
