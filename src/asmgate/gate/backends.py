"""Decision backends for borderline assemblies. Each returns P(fit to annotate), or None.

llm_logprobs  the local model, read by option probability: the model is shown the options
              as A/B and we read the probability of each letter from its first output
              token. No text is generated. This is the method the open "OpenJev" projects
              use, here done through Ollama or any OpenAI-compatible server so it runs on
              a Mac or under WSL.
llm_direct    the same local model asked for a JSON answer with its own stated confidence.
logreg        logistic regression on the profile comparisons (the cheap baseline to beat).
laya          Laya, an open encoder-only decision model (pip install laya).
jev           TypeSafe's hosted Jev model (needs an API key; sends the QC summary off-machine).
openjev_nli   AlexWortega/openjev fine-tuned cross-encoder checkpoints via transformers.
review        no model: every borderline case goes to a person.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from ..llm import LLMClient
from ..tools import UserError
from . import state as gate_state


@dataclass
class BackendResult:
    p: float | None                 # probability the assembly is fit to annotate
    note: str = ""                  # why p is None, or a short remark
    info: dict = field(default_factory=dict)


_clients: dict[tuple, LLMClient] = {}


def _client(cfg: Config) -> LLMClient:
    key = (cfg.get("llm.provider"), cfg.get("llm.base_url"), cfg.gate_model(), cfg.get("llm.num_ctx"))
    if key not in _clients:
        _clients[key] = LLMClient(cfg, model=cfg.gate_model())
    return _clients[key]


def _system(style: str) -> str:
    return gate_state.SYSTEM_PROMPT if style == "worded" else gate_state.SYSTEM_PROMPT_RAW


# -- local model, probability readout ------------------------------------------------
_STRIP = " \t\r\n.):,*\"'`([-"


def letter_mass(top: list[tuple[str, float]]) -> dict[str, float]:
    """Probability mass on the tokens that mean 'A' and 'B' among one position's candidates."""
    mass = {"A": 0.0, "B": 0.0}
    for token, logprob in top:
        key = token.strip(_STRIP).upper()
        if key in mass:
            mass[key] += math.exp(logprob)
    return mass


def read_option_probability(top_logprobs: list[list[tuple[str, float]]], min_mass: float
                            ) -> tuple[float | None, float]:
    """(P(A) among A/B, share of probability that was on A or B) from the first usable token."""
    best_total = 0.0
    for top in top_logprobs[:4]:
        mass = letter_mass(top)
        total = mass["A"] + mass["B"]
        best_total = max(best_total, total)
        if total >= min_mass:
            return mass["A"] / total, total
    return None, best_total


def _ab_prompt(qc: dict, style: str, swapped: bool) -> str:
    first, second = ("stop", "proceed") if swapped else ("proceed", "stop")
    return (
        "Quality-control findings for one bacterial genome assembly.\n\n"
        f"{gate_state.render_state(qc, style)}\n\n"
        f"Question: {gate_state.QUESTION}\n"
        f"A = {first}: {gate_state.OPTIONS[first]}.\n"
        f"B = {second}: {gate_state.OPTIONS[second]}.\n"
        "Answer with the single letter A or B."
    )


_PREFILL = "The answer is letter"


def llm_logprobs(cfg: Config, qc: dict) -> BackendResult:
    client = _client(cfg)
    style = str(cfg.get("gate.state_style", "worded"))
    min_mass = float(cfg.get("gate.min_option_mass", 0.5))
    orders = [False, True] if cfg.get("gate.symmetrize", True) else [False]
    values: list[float] = []
    info: dict = {"latency_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "readings": []}

    def ask(messages: list[dict]) -> tuple[float | None, float]:
        result = client.chat(messages, logprobs=20, max_tokens=4, think=False)
        info["latency_s"] += result.latency_s
        info["prompt_tokens"] += result.prompt_tokens
        info["completion_tokens"] += result.completion_tokens
        info["calls"] += 1
        return read_option_probability(result.top_logprobs, min_mass)

    for swapped in orders:
        messages = [{"role": "system", "content": _system(style)},
                    {"role": "user", "content": _ab_prompt(qc, style, swapped)}]
        p_a, mass = ask(messages)
        method = "first_token"
        if p_a is None and client.provider == "ollama":
            # The model started with something other than the letter. Ollama continues a
            # trailing assistant message, so start the answer for it and read the next token.
            p_a, mass_prefilled = ask([*messages, {"role": "assistant", "content": _PREFILL}])
            if p_a is not None:
                mass, method = mass_prefilled, "prefill"
        info["readings"].append({"swapped": swapped, "p_a": None if p_a is None else round(p_a, 4),
                                 "option_mass": round(mass, 4), "method": method})
        if p_a is not None:
            values.append(1.0 - p_a if swapped else p_a)
    info["latency_s"] = round(info["latency_s"], 3)
    if not values:
        if not any(r["option_mass"] > 0 for r in info["readings"]):
            note = ("the model server returned no usable token probabilities (needs Ollama 0.12.11 or newer, "
                    "or a server that supports logprobs, and thinking switched off)")
        else:
            note = "the model did not answer with A or B"
        return BackendResult(None, note, info)
    return BackendResult(sum(values) / len(values), "", info)


# -- local model, asked directly -----------------------------------------------------
_DIRECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "decision": {"type": "string", "enum": ["proceed", "stop"]},
        "confidence": {"type": "number"},
    },
    "required": ["reason", "decision", "confidence"],
}


def llm_direct(cfg: Config, qc: dict) -> BackendResult:
    client = _client(cfg)
    style = str(cfg.get("gate.state_style", "worded"))
    prompt = (
        "Quality-control findings for one bacterial genome assembly.\n\n"
        f"{gate_state.render_state(qc, style)}\n\n"
        f"Question: {gate_state.QUESTION}\n"
        f"proceed = {gate_state.OPTIONS['proceed']}.\n"
        f"stop = {gate_state.OPTIONS['stop']}.\n"
        'Reply with JSON: {"reason": one short sentence, "decision": "proceed" or "stop", '
        '"confidence": how likely your decision is right, from 0.5 to 1.0}.'
    )
    result = client.chat([{"role": "system", "content": _system(style)}, {"role": "user", "content": prompt}],
                         json_schema=_DIRECT_SCHEMA, max_tokens=300)
    info = {"latency_s": result.latency_s, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens, "calls": 1}
    text = result.content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    try:
        answer = json.loads(text)
        decision = str(answer["decision"]).strip().lower()
        confidence = float(answer["confidence"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return BackendResult(None, "the model's reply was not the requested JSON", {**info, "reply": text[:200]})
    if decision not in {"proceed", "stop"}:
        return BackendResult(None, f"the model answered '{decision}', not proceed or stop", info)
    if confidence > 1.0:  # models sometimes answer on a 0-100 scale
        confidence = confidence / 100.0
    confidence = min(1.0, max(0.5, confidence))
    info["model_reason"] = str(answer.get("reason", ""))[:300]
    return BackendResult(confidence if decision == "proceed" else 1.0 - confidence, "", info)


# -- logistic regression baseline ----------------------------------------------------
LOGREG_FEATURES = ["log2_length_ratio", "log2_contigs_ratio", "log2_n50_ratio", "gc_diff"]


def logreg_features(qc: dict) -> list[float] | None:
    """Feature vector from the profile comparisons; None when there is no profile."""
    cmp = qc.get("comparisons") or {}
    try:
        return [math.log2(max(cmp["total_length"]["ratio"], 1e-6)),
                math.log2(max(cmp["contigs"]["ratio"], 1e-6)),
                math.log2(max(cmp["n50"]["ratio"], 1e-6)),
                float(cmp["gc_percent"]["diff"])]
    except (KeyError, TypeError, ValueError):
        return None


def logreg_predict(model: dict, features: list[float]) -> float:
    z = float(model["bias"])
    for value, mean, scale, weight in zip(features, model["mean"], model["scale"], model["weights"], strict=True):
        z += weight * ((value - mean) / (scale or 1.0))
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


def logreg_model_path(cfg: Config) -> Path:
    return cfg.home / "models" / "gate_logreg.json"


def logreg(cfg: Config, qc: dict) -> BackendResult:
    path = logreg_model_path(cfg)
    if not path.is_file():
        return BackendResult(None, "no trained logistic-regression model (run `asmgate bench run` once to fit it)")
    features = logreg_features(qc)
    if features is None:
        return BackendResult(None, "no species profile, so the regression has no inputs")
    started = time.time()
    p = logreg_predict(json.loads(path.read_text()), features)
    return BackendResult(p, "", {"latency_s": round(time.time() - started, 5), "calls": 0})


# -- Laya ----------------------------------------------------------------------------
_laya_agents: dict[tuple, object] = {}


def laya(cfg: Config, qc: dict) -> BackendResult:
    try:
        import laya as laya_lib  # noqa: PLC0415 - optional dependency
    except ImportError:
        return BackendResult(None, "the laya package is not installed (pip install 'asmgate[laya]')")
    model, subfolder = str(cfg.get("laya.model")), str(cfg.get("laya.subfolder") or "")
    device = str(cfg.get("laya.device") or "") or None
    key = (model, subfolder, device)
    if key not in _laya_agents:
        _laya_agents[key] = laya_lib.load(os.path.expanduser(model) if model.startswith(("~", ".", "/")) else model,
                                          device=device, subfolder=subfolder or None)
    agent = _laya_agents[key]
    text = gate_state.render_state(qc, str(cfg.get("gate.state_style", "worded")))
    started = time.time()
    if str(cfg.get("laya.question", "noul")) == "choice":
        # Matches what `laya-train --question-id label --instructions ...` builds from a CSV.
        questions = {"label": {"type": "choice", "instructions": gate_state.LAYA_INSTRUCTIONS,
                               "criteria": ["proceed", "stop"]}}
        answer = agent.predict(text, questions)["answers"]["label"]
        p = float(answer["probabilities"]["proceed"])
    else:
        questions = {"fit": {"type": "noul", "instructions": gate_state.STATEMENT}}
        p = float(agent.predict(text, questions)["answers"]["fit"]["noul"])
    return BackendResult(p, "", {"latency_s": round(time.time() - started, 3), "calls": 1})


# -- Jev (hosted) --------------------------------------------------------------------
def jev(cfg: Config, qc: dict) -> BackendResult:
    import httpx  # noqa: PLC0415

    key = os.environ.get(str(cfg.get("jev.api_key_env", "JEV_API_KEY")), "")
    if not key:
        return BackendResult(None, f"no API key in ${cfg.get('jev.api_key_env', 'JEV_API_KEY')}")
    base = str(cfg.get("jev.base_url")).rstrip("/")
    question: dict = {"type": "noul", "instructions": gate_state.STATEMENT}
    wants_criteria = str(cfg.get("jev.noul_criteria", "auto")).lower()
    if wants_criteria == "on" or (wants_criteria == "auto" and "openrouter" in base):
        question["criteria"] = {"true": gate_state.OPTIONS["proceed"], "false": gate_state.OPTIONS["stop"]}
    body = {"model": str(cfg.get("jev.model")),
            "state": gate_state.render_state(qc, str(cfg.get("gate.state_style", "worded"))),
            "questions": {"fit": question}}
    started = time.time()
    try:
        response = httpx.post(f"{base}/systemone", json=body, headers={"Authorization": f"Bearer {key}"},
                              timeout=float(cfg.get("jev.timeout_s", 60)))
    except httpx.HTTPError as err:
        return BackendResult(None, f"could not reach Jev at {base} ({err.__class__.__name__})")
    info = {"latency_s": round(time.time() - started, 3), "calls": 1}
    if response.status_code >= 400:
        return BackendResult(None, f"Jev returned HTTP {response.status_code}: {response.text[:200]}", info)
    try:
        data = response.json()
        p = float(data["answers"]["fit"]["noul"])
    except (ValueError, KeyError, TypeError):
        return BackendResult(None, f"unexpected Jev reply: {response.text[:200]}", info)
    usage = data.get("usage") or {}
    info["prompt_tokens"] = int(usage.get("input_tokens") or 0)
    return BackendResult(min(1.0, max(0.0, p)), "", info)


# -- OpenJev fine-tuned cross-encoder ------------------------------------------------
_openjev_models: dict[tuple, tuple] = {}


def openjev_nli(cfg: Config, qc: dict) -> BackendResult:
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415
    except ImportError:
        return BackendResult(None, "transformers/torch are not installed (pip install 'asmgate[openjev]')")
    model_id, subfolder = str(cfg.get("openjev.model")), str(cfg.get("openjev.subfolder") or "")
    if not subfolder:
        return BackendResult(None, "set [openjev] subfolder to the checkpoint to use (see the model card)")
    device = str(cfg.get("openjev.device") or "")
    if not device:
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    key = (model_id, subfolder, device)
    if key not in _openjev_models:
        tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder=subfolder)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, subfolder=subfolder).to(device).eval()
        _openjev_models[key] = (tokenizer, model)
    tokenizer, model = _openjev_models[key]
    premise = gate_state.render_state(qc, str(cfg.get("gate.state_style", "worded")))
    template = getattr(model.config, "nli_template", None)
    started = time.time()
    if template:
        encoded = tokenizer(template.format(premise=premise, hypothesis=gate_state.STATEMENT),
                            return_tensors="pt", truncation=True)
    else:
        encoded = tokenizer(premise, gate_state.STATEMENT, return_tensors="pt", truncation=True)
    with torch.no_grad():
        probs = torch.softmax(model(**{k: v.to(device) for k, v in encoded.items()}).logits[0].float(), dim=-1)
    labels = {str(name).lower(): float(probs[int(index)]) for index, name in model.config.id2label.items()}
    entail, contra = labels.get("entailment"), labels.get("contradiction")
    info = {"latency_s": round(time.time() - started, 3), "calls": 1, "labels": labels}
    if entail is None or contra is None or (entail + contra) <= 0:
        return BackendResult(None, f"the checkpoint's labels are {sorted(labels)}, expected entailment/contradiction", info)
    return BackendResult(entail / (entail + contra), "", info)


def review(cfg: Config, qc: dict) -> BackendResult:  # noqa: ARG001
    return BackendResult(None, "no decision model is configured")


BACKENDS = {
    "llm_logprobs": llm_logprobs,
    "llm_direct": llm_direct,
    "logreg": logreg,
    "laya": laya,
    "jev": jev,
    "openjev_nli": openjev_nli,
    "review": review,
}


def backend_label(cfg: Config, name: str) -> str:
    """Name recorded with each decision, e.g. 'llm_logprobs:qwen3.5:9b'."""
    if name in {"llm_logprobs", "llm_direct"}:
        return f"{name}:{cfg.gate_model()}"
    if name == "jev":
        return f"jev:{cfg.get('jev.model')}"
    if name == "laya":
        return f"laya:{cfg.get('laya.model')}" + (f"/{cfg.get('laya.subfolder')}" if cfg.get("laya.subfolder") else "")
    if name == "openjev_nli":
        return f"openjev_nli:{cfg.get('openjev.model')}/{cfg.get('openjev.subfolder')}"
    return name


def describe_backend(cfg: Config, name: str) -> str:
    """Who decides borderline cases, in plain words (for messages; `backend_label` is the record key)."""
    if name == "llm_logprobs":
        return f"{cfg.gate_model()}, token-probability readout"
    if name == "llm_direct":
        return f"{cfg.gate_model()}, asked for a JSON answer"
    if name == "logreg":
        return "logistic regression on the profile comparisons"
    if name == "jev":
        return f"hosted Jev, {cfg.get('jev.model')}"
    if name == "laya":
        return f"Laya, {cfg.get('laya.model')}"
    if name == "openjev_nli":
        return f"OpenJev checkpoint {cfg.get('openjev.model')}/{cfg.get('openjev.subfolder')}"
    return name


def run_backend(cfg: Config, name: str, qc: dict) -> BackendResult:
    if name not in BACKENDS:
        raise UserError(f"Unknown gate backend '{name}'.", f"Choose one of: {', '.join(BACKENDS)}.")
    # A model that cannot be reached, or a backend that breaks, must never turn into a pass
    # or crash the pipeline: report it, and the gate falls back to review by a person.
    try:
        return BACKENDS[name](cfg, qc)
    except UserError as err:
        return BackendResult(None, f"{err.message} {err.fix}".strip())
    except Exception as err:  # noqa: BLE001
        return BackendResult(None, f"{name} failed with {err.__class__.__name__}: {str(err)[:200]}")
