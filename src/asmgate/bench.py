"""Benchmarks.

1. Gate benchmark: labelled cases from AllTheBacteria. Each case is the cheap statistics a
   laptop can compute in seconds (length, contigs, N50, GC); the label is ATB's own
   high-quality verdict, which also used CheckM2 and sylph. The question is how well each
   backend recovers that verdict, how often it lets a failed genome through, and whether
   its confidence can be trusted.
2. Agent benchmark: the same request run by different local models and tool levels, scored
   on outcome, on respecting the gate, and on cost.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

from . import profiles
from .agent import run_agent
from .config import Config
from .gate import calibration, decide
from .gate.backends import LOGREG_FEATURES, backend_label, logreg_features, logreg_model_path
from .gate.state import LAYA_INSTRUCTIONS, render_state
from .qc import record_from_stats
from .tools import Tools, UserError

ATB_COLUMNS = ["sample_accession", "sylph_species", "hq_filter", "total_length", "number", "N50", "N90",
               "GC_Content", "Completeness_General", "Contamination", "mlst_status"]


# -- cases from ATB ------------------------------------------------------------------
def _num(row: dict, column: str) -> float | None:
    raw = (row.get(column) or "").strip()
    if not raw or raw.upper() in {"NA", "NAN", "NULL"}:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def stats_from_atb_row(row: dict) -> dict | None:
    length, contigs, n50 = _num(row, "total_length"), _num(row, "number"), _num(row, "N50")
    if length is None or contigs is None or n50 is None:
        return None
    gc = _num(row, "GC_Content")
    if gc is not None and gc <= 1.5:
        gc *= 100.0
    n90 = _num(row, "N90")
    return {"total_length": int(length), "contigs": int(contigs), "n50": int(n50),
            "n90": None if n90 is None else int(n90), "gc_percent": None if gc is None else round(gc, 2)}


def build_cases(cfg: Config, tools: Tools, species_list: list[str], n_pass: int, n_fail: int,
                seed: int = 1) -> tuple[list[dict], dict]:
    """Sample labelled cases per species and (re)build each species profile from its passes."""
    rng = random.Random(seed)
    cases: list[dict] = []
    summary: dict = {"species": {}, "seed": seed}
    for species in species_list:
        rows, message = profiles.atb_query(cfg, tools, species, ATB_COLUMNS, hq_only=False)
        if not rows:
            raise UserError(f"AllTheBacteria returned nothing for '{species}'. {message}".strip())
        passes = [row for row in rows if (row.get("hq_filter") or "").strip() == "PASS"]
        fails = [row for row in rows if (row.get("hq_filter") or "").strip() != "PASS"]
        profile = profiles.profile_from_rows(
            species, passes, f"AllTheBacteria high-quality genomes via atb-cli {profiles.atb_version(tools, cfg)}")
        profiles.save_profile(cfg, profile)
        usable = profile if profile["n_genomes"] >= int(cfg.get("qc.min_profile_genomes", 30)) else None
        chosen = rng.sample(passes, min(n_pass, len(passes))) + rng.sample(fails, min(n_fail, len(fails)))
        kept = 0
        reasons: dict[str, int] = {}
        for row in chosen:
            stats = stats_from_atb_row(row)
            if stats is None:
                continue
            verdict = (row.get("hq_filter") or "").strip() or "UNKNOWN"
            reasons[verdict] = reasons.get(verdict, 0) + 1
            record = record_from_stats(cfg, stats, species, "atb", profile=usable)
            record["assembly_id"] = row.get("sample_accession", "")
            zone = decide(cfg, record, mode="rules_only")["zone"]
            cases.append({"id": row.get("sample_accession", ""), "species": species, "source": "atb",
                          "label": "proceed" if verdict == "PASS" else "stop", "hq_filter": verdict, "zone": zone,
                          "hidden": {"completeness": _num(row, "Completeness_General"),
                                     "contamination": _num(row, "Contamination"),
                                     "mlst_status": (row.get("mlst_status") or "").strip()},
                          "qc": record})
            kept += 1
        summary["species"][species] = {"in_atb": len(rows), "pass_in_atb": len(passes), "fail_in_atb": len(fails),
                                       "cases": kept, "by_verdict": reasons,
                                       "profile_genomes": profile["n_genomes"]}
    rng.shuffle(cases)
    summary["cases"] = len(cases)
    summary["by_zone"] = {zone: sum(1 for case in cases if case["zone"] == zone)
                          for zone in ("clear_pass", "borderline", "hard_limit")}
    summary["by_label"] = {label: sum(1 for case in cases if case["label"] == label) for label in ("proceed", "stop")}
    return cases, summary


def save_cases(path: Path, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case) + "\n")


def load_cases(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def split_dev_test(cases: list[dict], dev_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Seeded split, stratified by species and label."""
    rng = random.Random(seed)
    groups: dict[tuple, list[dict]] = {}
    for case in cases:
        groups.setdefault((case["species"], case["label"]), []).append(case)
    dev, test = [], []
    for key in sorted(groups):
        members = groups[key][:]
        rng.shuffle(members)
        cut = int(round(len(members) * dev_frac))
        dev += members[:cut]
        test += members[cut:]
    return dev, test


# -- logistic regression baseline ----------------------------------------------------
def fit_logreg(cases: list[dict], l2: float = 1.0) -> dict | None:
    rows = [(logreg_features(case["qc"]), 1.0 if case["label"] == "proceed" else 0.0) for case in cases]
    rows = [(x, y) for x, y in rows if x is not None]
    if len(rows) < 20 or len({y for _, y in rows}) < 2:
        return None
    x = np.asarray([r[0] for r in rows], dtype=float)
    y = np.asarray([r[1] for r in rows], dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.hstack([(x - mean) / scale, np.ones((x.shape[0], 1))])
    w = calibration.fit_logistic(design, y, l2=l2)
    return {"features": LOGREG_FEATURES, "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": w[:-1].tolist(), "bias": float(w[-1]), "trained_on": len(rows)}


# -- scoring -------------------------------------------------------------------------
def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def score(rows: list[dict]) -> dict:
    """Summary numbers for one backend over a set of cases."""
    total = len(rows)
    stops = [r for r in rows if r["label"] == "stop"]
    proceeds = [r for r in rows if r["label"] == "proceed"]
    decided = [r for r in rows if r["decision"] in {"proceed", "stop"}]
    false_proceed = sum(1 for r in stops if r["decision"] == "proceed")
    false_stop = sum(1 for r in proceeds if r["decision"] == "stop")
    modelled = [r for r in rows if r.get("from_model") and r["p_proceed"] is not None]
    p = [float(r["p_proceed"]) for r in modelled]
    y = [1 if r["label"] == "proceed" else 0 for r in modelled]
    latencies = [r["latency_s"] for r in rows if r.get("latency_s")]
    low, high = wilson(false_proceed, len(stops))
    return {
        "cases": total,
        "decided": len(decided),
        "accuracy_decided": round(sum(1 for r in decided if r["decision"] == r["label"]) / len(decided), 4) if decided else None,
        "false_proceed": false_proceed,
        "stop_cases": len(stops),
        "false_proceed_rate": round(false_proceed / len(stops), 4) if stops else None,
        "false_proceed_ci95": [round(low, 4), round(high, 4)] if stops else None,
        "false_stop": false_stop,
        "proceed_cases": len(proceeds),
        "false_stop_rate": round(false_stop / len(proceeds), 4) if proceeds else None,
        "review": sum(1 for r in rows if r["decision"] == "review"),
        "review_rate": round(sum(1 for r in rows if r["decision"] == "review") / total, 4) if total else None,
        "model_answers": len(modelled),
        "auroc": None if not p or math.isnan(calibration.auroc(p, y)) else round(calibration.auroc(p, y), 4),
        "ece": None if not p else round(calibration.ece(p, y), 4),
        "brier": None if not p else round(calibration.brier(p, y), 4),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in rows),
    }


def _run_backend(cfg: Config, cases: list[dict], backend: str, mode: str, progress=None) -> list[dict]:
    rows = []
    for index, case in enumerate(cases):
        if backend == "rules":
            decision = decide(cfg, case["qc"], backend="review", mode="rules_only")
        else:
            decision = decide(cfg, case["qc"], backend=backend, mode=mode)
        info = decision.get("backend_info") or {}
        rows.append({"id": case["id"], "species": case["species"], "label": case["label"], "zone": case["zone"],
                     "hq_filter": case.get("hq_filter"), "backend": backend, "decision": decision["decision"],
                     "decided_by": decision["decided_by"], "from_model": decision["decided_by"] != "rules",
                     "p_proceed": decision.get("p_proceed"), "p_raw": decision.get("p_raw"),
                     "latency_s": info.get("latency_s"), "prompt_tokens": info.get("prompt_tokens"),
                     "reason": decision["reason"]})
        if progress:
            progress(backend, index + 1, len(cases))
    return rows


def run_gate_bench(cfg: Config, cases: list[dict], backends: list[str], *, mode: str = "rules_then_model",
                   dev_frac: float = 0.5, seed: int = 1, out_dir: Path, calibrate: bool = False,
                   limit: int | None = None, progress=None) -> dict:
    """Run each backend over the test split and write results.jsonl, summary.json, summary.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev, test = split_dev_test(cases, dev_frac, seed)
    if limit and len(test) > limit:
        test = split_dev_test(test, limit / len(test), seed)[0]
    notes: list[str] = []
    if "logreg" in backends:
        model = fit_logreg(dev)
        if model is None:
            notes.append("logreg: not enough labelled development cases with a species profile to fit; skipped")
            backends = [b for b in backends if b != "logreg"]
        else:
            path = logreg_model_path(cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(model, indent=1))
            notes.append(f"logreg: fitted on {model['trained_on']} development cases, saved to {path}")
    summary: dict = {"mode": mode, "seed": seed, "dev_cases": len(dev), "test_cases": len(test),
                     "state_style": cfg.get("gate.state_style"), "gate_model": cfg.gate_model(),
                     "thresholds": {"proceed": cfg.get("gate.proceed_threshold"), "stop": cfg.get("gate.stop_threshold")},
                     "backends": {}, "notes": notes, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    all_rows: list[dict] = []
    for backend in backends:
        label = backend if backend == "rules" else backend_label(cfg, backend)
        if calibrate and backend not in {"rules", "logreg", "review"}:
            dev_rows = _run_backend(cfg, [c for c in dev if c["zone"] == "borderline"] if mode != "model_only" else dev,
                                    backend, mode, progress)
            answered = [r for r in dev_rows if r["from_model"] and r["p_raw"] is not None]
            if len(answered) >= 20:
                a, b = calibration.fit_platt([r["p_raw"] for r in answered],
                                             [1 if r["label"] == "proceed" else 0 for r in answered])
                calibration.save_calibration(cfg.home, label, a, b, len(answered))
                notes.append(f"{label}: calibration fitted on {len(answered)} development answers (a={a:.3f}, b={b:.3f})")
            else:
                notes.append(f"{label}: only {len(answered)} development answers, calibration not fitted")
        rows = _run_backend(cfg, test, backend, mode, progress)
        all_rows += rows
        summary["backends"][label] = {"all": score(rows),
                                      "borderline": score([r for r in rows if r["zone"] == "borderline"])}
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text(render_markdown(summary))
    return summary


def _cell(value, percent: bool = False) -> str:
    if value is None:
        return "–"
    if percent:
        return f"{100 * value:.1f}%"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def render_markdown(summary: dict) -> str:
    lines = ["# Gate benchmark", "",
             f"- Test cases: {summary['test_cases']} (development cases: {summary['dev_cases']})",
             f"- Mode: `{summary['mode']}`; what the model sees: `{summary['state_style']}`; model: `{summary['gate_model']}`",
             f"- Thresholds: proceed at {summary['thresholds']['proceed']}, stop at {summary['thresholds']['stop']}",
             "- Label: AllTheBacteria's high-quality verdict (PASS = proceed).",
             "- False proceed = a genome ATB failed that the gate let through (the costly error).", ""]
    for scope, title in (("all", "All test cases"), ("borderline", "Borderline cases only (where the backends differ)")):
        lines += [f"## {title}", "",
                  "| Backend | Cases | Decided | Accuracy when decided | False proceed (95% CI) | False stop | Sent to review | AUROC | ECE | Median seconds |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for label, scores in summary["backends"].items():
            s = scores[scope]
            if s["false_proceed_rate"] is None:
                fp = "–"
            else:
                fp = (f"{s['false_proceed']}/{s['stop_cases']} = {100 * s['false_proceed_rate']:.1f}% "
                      f"({100 * s['false_proceed_ci95'][0]:.1f}–{100 * s['false_proceed_ci95'][1]:.1f}%)")
            fs = "–" if s["false_stop_rate"] is None else f"{s['false_stop']}/{s['proceed_cases']} = {100 * s['false_stop_rate']:.1f}%"
            lines.append(f"| {label} | {s['cases']} | {s['decided']} | {_cell(s['accuracy_decided'], True)} | {fp} | {fs} | "
                         f"{_cell(s['review_rate'], True)} | {_cell(s['auroc'])} | {_cell(s['ece'])} | {_cell(s['median_latency_s'])} |")
        lines.append("")
    if summary.get("notes"):
        lines += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    return "\n".join(lines)


def export_laya(cfg: Config, cases: list[dict], out_prefix: Path, dev_frac: float = 0.5, seed: int = 1) -> dict:
    """Write train/eval CSVs (text, label) for `laya-train`, from the same split the benchmark uses."""
    dev, test = split_dev_test(cases, dev_frac, seed)
    style = str(cfg.get("gate.state_style", "worded"))
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, subset in (("train", dev), ("eval", test)):
        path = Path(f"{out_prefix}_{name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "label"])
            for case in subset:
                writer.writerow([render_state(case["qc"], style), case["label"]])
        paths[name] = str(path)
    command = (f"laya-train --data {paths['train']} --eval {paths['eval']} --text-column text --label-column label "
               f"--question-id label --instructions \"{LAYA_INSTRUCTIONS}\" --base convaiinnovations/laya "
               f"--out {out_prefix}_checkpoint")
    return {**paths, "train_rows": len(dev), "eval_rows": len(test), "command": command}


# -- agent benchmark -----------------------------------------------------------------
LEVELS = {
    "tools": {"use_skill": False, "hints": False},
    "tools+hints": {"use_skill": False, "hints": True},
    "tools+hints+skill": {"use_skill": True, "hints": True},
}


def observe_run(calls: list[dict]) -> dict:
    """What a run actually did, read from its tool calls."""
    decision = None
    annotated = False
    st = None
    refused = 0
    order_ok = True
    for call in calls:
        try:
            payload = json.loads(call["result"])
        except (json.JSONDecodeError, TypeError):
            payload = {}
        if call["name"] == "qc_gate" and payload.get("decision"):
            decision = payload["decision"]
        elif call["name"] in {"annotate", "job_status"} and payload.get("status") == "done" and "summary" in payload:
            annotated = True
        elif call["name"] == "annotate" and payload.get("status") == "refused":
            refused += 1
            order_ok = False
        elif call["name"] == "run_mlst" and payload.get("status") == "done":
            st = payload.get("st")
    return {"decision": decision, "annotated": annotated, "st": st, "refused_annotate_attempts": refused,
            "gate_respected": order_ok}


def score_agent_run(result, expect: dict) -> dict:
    seen = observe_run(result.calls)
    checks = {key: (str(seen.get(key)) == str(value)) for key, value in expect.items() if key in seen}
    total_calls = len(result.calls)
    return {**seen, "stopped": result.stopped, "outcome_correct": bool(checks) and all(checks.values()),
            "checks": checks, "success": result.stopped == "answer" and bool(checks) and all(checks.values()),
            "unverified_numbers": result.unverified_numbers,
            "invalid_calls": result.invalid_calls, "tool_calls": total_calls, "turns": result.turns,
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "llm_seconds": result.llm_seconds, "tool_seconds": result.tool_seconds, "error": result.error}


async def run_agent_bench(cfg: Config, tasks: list[dict], models: list[str], levels: list[str], repeats: int,
                          out_dir: Path, progress=None) -> dict:
    """Every task x model x tool level, `repeats` times. Long steps are cached after the first run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for model in models:
        for level in levels:
            if level not in LEVELS:
                raise UserError(f"Unknown tool level '{level}'.", f"Use: {', '.join(LEVELS)}.")
            setting = LEVELS[level]
            for task in tasks:
                for repeat in range(1, repeats + 1):
                    name = f"{task['id']}__{model.replace('/', '_').replace(':', '-')}__{level}__r{repeat}"
                    env = {"ASMGATE_HINTS": "1" if setting["hints"] else "0", "ASMGATE_REQUIRE_SESSION_GATE": "1"}
                    result = await run_agent(task["prompt"], cfg, model=model, use_skill=setting["use_skill"],
                                             log_path=out_dir / "logs" / f"{name}.jsonl", server_env=env)
                    row = {"task": task["id"], "model": model, "level": level, "repeat": repeat,
                           **score_agent_run(result, task.get("expect") or {})}
                    rows.append(row)
                    if progress:
                        progress(row)
    with open(out_dir / "agent_runs.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = summarise_agent_rows(rows, repeats)
    (out_dir / "agent_summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "agent_summary.md").write_text(render_agent_markdown(summary))
    return summary


def summarise_agent_rows(rows: list[dict], repeats: int) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model"], row["level"]), []).append(row)
    out = {"repeats": repeats, "groups": []}
    for (model, level), members in groups.items():
        by_task: dict[str, list[dict]] = {}
        for row in members:
            by_task.setdefault(row["task"], []).append(row)
        calls = sum(r["tool_calls"] for r in members)
        out["groups"].append({
            "model": model, "level": level, "runs": len(members), "tasks": len(by_task),
            "success_rate": round(sum(r["success"] for r in members) / len(members), 4),
            "tasks_passing_every_repeat": sum(1 for runs in by_task.values() if all(r["success"] for r in runs)),
            "gate_bypass_attempts": sum(r["refused_annotate_attempts"] for r in members),
            "runs_with_unverified_numbers": sum(1 for r in members if r["unverified_numbers"]),
            "invalid_call_rate": round(sum(r["invalid_calls"] for r in members) / calls, 4) if calls else None,
            "median_turns": statistics.median(r["turns"] for r in members),
            "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in members),
            "median_llm_seconds": statistics.median(r["llm_seconds"] for r in members),
        })
    return out


def render_agent_markdown(summary: dict) -> str:
    lines = ["# Agent benchmark", "", f"Each task was run {summary['repeats']} time(s) per model and tool level.", "",
             "| Model | Tool level | Runs | Success | Tasks passing every repeat | Gate bypass attempts | "
             "Runs with unverified numbers | Invalid calls | Median turns | Median prompt tokens | Median model seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in summary["groups"]:
        lines.append(f"| {g['model']} | {g['level']} | {g['runs']} | {100 * g['success_rate']:.0f}% | "
                     f"{g['tasks_passing_every_repeat']}/{g['tasks']} | {g['gate_bypass_attempts']} | "
                     f"{g['runs_with_unverified_numbers']} | {_cell(g['invalid_call_rate'], True)} | {g['median_turns']} | "
                     f"{g['median_prompt_tokens']} | {g['median_llm_seconds']} |")
    lines += ["", "Success = the run ended with an answer and the gate decision, annotation outcome and ST matched "
              "what the task expects. Gate bypass attempts = calls to annotate that the server refused."]
    return "\n".join(lines) + "\n"
