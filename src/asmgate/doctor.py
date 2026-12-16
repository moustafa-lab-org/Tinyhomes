"""`asmgate doctor`: check that every part is installed and reachable, and say how to fix what is not."""
from __future__ import annotations

import os
import platform
import subprocess

from . import profiles
from .config import Config
from .gate.backends import backend_label, describe_backend, read_option_probability
from .gate.calibration import load_calibration
from .llm import LLMClient
from .tools import Tools, UserError, default_cpus, default_ram_gb, system_ram_gb


def _run(tools: Tools, tool: str, args: list[str], timeout: int = 120) -> tuple[int, str]:
    try:
        cmd, env = tools.command(tool, args)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, **env}, stdin=subprocess.DEVNULL)
        return proc.returncode, proc.stdout + proc.stderr
    except UserError as err:
        return 127, err.message
    except (OSError, subprocess.SubprocessError) as err:
        return 126, str(err)


def run_checks(cfg: Config, probe_model: bool = True) -> list[dict]:
    """Each check: {name, ok (True / False / None for 'optional, absent'), detail, fix}."""
    tools = Tools(cfg)
    checks: list[dict] = []

    def add(name: str, ok: bool | None, detail: str, fix: str = "") -> None:
        checks.append({"name": name, "ok": ok, "detail": detail, "fix": fix})

    add("system", True, f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores, "
        f"{system_ram_gb():.0f} GB memory; tools will use {default_cpus(cfg)} cores and {default_ram_gb(cfg)} GB")
    try:
        cfg.ensure_dirs()
        add("home folder", True, f"{cfg.home} (config: {cfg.source or 'built-in defaults'})")
    except OSError as err:
        add("home folder", False, f"cannot write to {cfg.home}: {err}", "Set ASMGATE_HOME to a writable folder.")

    install_fix = "Run ./install.sh, or create the tools environment and set [tools] env_prefix (see README)."
    if tools.runner == "docker":
        docker = tools.find(str(cfg.get("tools.docker.binary", "docker")))
        add("docker", docker is not None, docker or "not found", "Install Docker Desktop and start it.")
    for tool in ("shovill", "prokka", "mlst"):
        if not tools.available(tool):
            add(tool, False, "not found", install_fix)
            continue
        add(tool, True, f"version {tools.version(tool)}" + (f" at {tools.find(tool)}" if tools.runner == "native" else ""))
    if tools.runner == "native":
        if tools.available("shovill"):
            code, text = _run(tools, "shovill", ["--check"])
            problem = next((line for line in text.splitlines() if "can't" in line.lower() or "not find" in line.lower()), "")
            add("shovill dependencies", code == 0, "all found" if code == 0 else (problem or text.strip()[-200:]),
                "" if code == 0 else "Reinstall Shovill from bioconda so its helper programs come with it.")
        if tools.available("prokka"):
            code, text = _run(tools, "prokka", ["--listdb"])
            kingdoms = next((line.split("Kingdoms:")[1].strip() for line in text.splitlines() if "Kingdoms:" in line), "")
            add("prokka databases", bool(kingdoms), f"kingdoms: {kingdoms}" if kingdoms else "no indexed databases",
                "" if kingdoms else "Run `prokka --setupdb` once in the tools environment.")
        if tools.available("mlst"):
            code, text = _run(tools, "mlst", ["--check"])
            add("mlst dependencies", code == 0, "all found" if code == 0 else text.strip()[-200:],
                "" if code == 0 else "Reinstall mlst from bioconda (it needs blastn and any2fasta).")
    if str(cfg.get("qc.checkm2", "off")).lower() == "on":
        add("checkm2", tools.available("checkm2"), tools.version("checkm2") if tools.available("checkm2") else "not found",
            "Install CheckM2 or set qc.checkm2 = \"off\".")

    atb = tools.find(str(cfg.get("tools.atb", "atb")))
    if atb is None:
        add("atb (AllTheBacteria CLI)", None, "not found: species profiles cannot be built on this machine",
            "Run `./install.sh --with-atb` in the asmgate folder, then `atb fetch` (about 2 GB, once).")
    else:
        try:
            rows, _ = profiles.atb_query(cfg, tools, "Escherichia coli", ["sample_accession"], hq_only=True, limit=1,
                                         timeout_s=120)
            add("atb (AllTheBacteria CLI)", bool(rows), f"version {profiles.atb_version(tools, cfg)}, tables "
                + ("readable" if rows else "returned nothing for E. coli"), "" if rows else "Run `atb fetch`.")
        except UserError as err:
            add("atb (AllTheBacteria CLI)", False, err.message, err.fix or "Run `atb fetch`.")
    known = profiles.list_profiles(cfg)
    add("species profiles", bool(known) or None,
        ", ".join(f"{p['species']} ({p['n_genomes']:,})" for p in known) if known else "none built yet: every "
        "assembly will be treated as borderline",
        "" if known else "asmgate profile build \"Staphylococcus aureus\" \"Escherichia coli\" ...")

    backend = str(cfg.get("gate.backend"))
    calibrated = backend_label(cfg, backend) in load_calibration(cfg.home)
    method = " (the method of the OpenJev projects, run on this local model)" if backend == "llm_logprobs" else ""
    if backend == "review" or cfg.get("gate.mode") == "rules_only":
        add("gate", True, "clear cases are decided by rules; borderline ones go to a person (no decision model in use)")
    else:
        add("gate", True, f"clear cases are decided by rules; borderline ones by backend '{backend}': "
            f"{describe_backend(cfg, backend)}{method}. Proceed at or above {cfg.get('gate.proceed_threshold')}, "
            f"stop at or below {cfg.get('gate.stop_threshold')}, a person in between ("
            + ("calibrated on benchmark cases" if calibrated else
               "default settings, not calibrated: `asmgate bench run --calibrate`") + ")")
    client = LLMClient(cfg)
    try:
        models = client.list_models()
    except Exception as err:  # noqa: BLE001
        add("model server", False, f"{client.base_url} not reachable ({err.__class__.__name__})", client._start_hint())
        client.close()
        return checks
    add("model server", True, f"{client.provider} at {client.base_url}, {len(models)} model(s) installed")
    wanted = {cfg.get("llm.model"), cfg.gate_model()}
    for model in sorted(wanted):
        present = model in models or f"{model}:latest" in models
        add(f"model {model}", present, "installed" if present else "not installed",
            "" if present else (f"ollama pull {model}" if client.provider == "ollama" else "Load it in your model server."))
    if probe_model and all(c["ok"] for c in checks if c["name"].startswith("model ")):
        gate_client = LLMClient(cfg, model=cfg.gate_model())
        try:
            reply = gate_client.chat([{"role": "user", "content": "Is water wet?\nA = yes\nB = no\n"
                                                                  "Answer with the single letter A or B."}],
                                     logprobs=20, max_tokens=4, think=False)
            has = bool(reply.top_logprobs and reply.top_logprobs[0])
            _, mass = read_option_probability(reply.top_logprobs, float(cfg.get("gate.min_option_mass", 0.5)))
            if not has:
                add("token probabilities", False, "not returned by the server",
                    "Update Ollama (0.12.11 or newer), or set gate.backend = \"llm_direct\".")
            else:
                usable = mass >= float(cfg.get("gate.min_option_mass", 0.5))
                add("token probabilities", usable, f"returned; {100 * mass:.0f}% of the first token's probability "
                    "was on the answer letters", "" if usable else
                    "This model does not answer with the bare letter (is thinking on?). Keep llm.think = false, "
                    "or set gate.backend = \"llm_direct\".")
            tool = [{"type": "function", "function": {"name": "ping", "description": "Reply to a ping.",
                                                      "parameters": {"type": "object", "properties": {}}}}]
            agent_client = LLMClient(cfg)
            try:
                reply = agent_client.chat([{"role": "user", "content": "Call the ping tool."}], tools=tool, max_tokens=60)
                called = any(call["name"] == "ping" for call in reply.tool_calls)
                add("tool calling", called, "the model called a test tool" if called else
                    "the model did not call the test tool", "" if called else
                    "Use a model with reliable tool calling (qwen3.5:9b or larger).")
            finally:
                agent_client.close()
        except UserError as err:
            add("model probe", False, err.message, err.fix)
        finally:
            gate_client.close()
    client.close()
    return checks


def render(checks: list[dict]) -> str:
    lines = []
    for check in checks:
        mark = {True: "ok  ", False: "FAIL", None: "--  "}[check["ok"]]
        lines.append(f"[{mark}] {check['name']}: {check['detail']}")
        if check["fix"] and check["ok"] is not True:
            lines.append(f"       fix: {check['fix']}")
    failed = sum(1 for check in checks if check["ok"] is False)
    lines.append("")
    lines.append("All required checks passed." if not failed else f"{failed} check(s) failed.")
    return "\n".join(lines)
