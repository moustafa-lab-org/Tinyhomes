"""The quality gate: proceed to annotation, stop, or ask a person.

Three zones, cheapest first:
  1. hard limit broken            -> stop      (code)
  2. everything typical           -> proceed   (code)
  3. anything else is borderline  -> a decision backend gives P(fit to annotate);
     at or above the proceed threshold -> proceed, at or below the stop threshold -> stop,
     in between (or no usable answer)  -> review by a person.
"""
from __future__ import annotations

from ..config import Config
from . import calibration
from .backends import BackendResult, backend_label, describe_backend, run_backend
from .state import flagged

NEXT_HINT = {
    "proceed": "Call annotate with this assembly.",
    "stop": "Do not call annotate. Tell the user this assembly was stopped at the quality gate, and why.",
    "review": "Do not call annotate. Tell the user a person needs to review this assembly, and why.",
}


def decide(cfg: Config, qc: dict, backend: str | None = None, mode: str | None = None) -> dict:
    """Decide for one QC record. Pure: reads config (and maybe a model), writes nothing."""
    mode = mode or str(cfg.get("gate.mode", "rules_then_model"))
    backend = backend or str(cfg.get("gate.backend", "llm_logprobs"))
    species = qc.get("species") or "the species"
    base = {"assembly_id": qc["assembly_id"], "species": qc.get("species"), "mode": mode}

    if qc["hard_failures"]:
        return {**base, "decision": "stop", "zone": "hard_limit", "decided_by": "rules", "p_proceed": 0.0,
                "confidence": 1.0, "reason": "Hard limit broken: " + "; ".join(qc["hard_failures"]) + "."}

    not_clear = qc.get("not_clear") or []
    if mode != "model_only" and not not_clear:
        count = qc["profile"]["n_genomes"] if qc.get("profile") else 0
        return {**base, "decision": "proceed", "zone": "clear_pass", "decided_by": "rules", "p_proceed": 1.0,
                "confidence": 1.0,
                "reason": f"Every check is typical for {species} ({count:,} reference genomes)."}

    why = "; ".join(not_clear) if not_clear else "no finding stands out"
    if mode == "rules_only" or backend == "review":
        return {**base, "decision": "review", "zone": "borderline", "decided_by": "rules", "p_proceed": None,
                "confidence": None,
                "reason": f"Borderline: {why}. No decision model is in use, so a person should decide."}

    label = backend_label(cfg, backend)
    result: BackendResult = run_backend(cfg, backend, qc)
    if result.p is None:
        return {**base, "decision": "review", "zone": "borderline", "decided_by": label, "p_proceed": None,
                "confidence": None, "backend_info": result.info,
                "reason": f"Borderline: {why}. The decision model ({describe_backend(cfg, backend)}) gave no "
                          f"usable answer ({result.note}), so a person should decide."}

    p_raw = float(result.p)
    cal = calibration.load_calibration(cfg.home).get(label)
    p = calibration.apply_platt(p_raw, cal["a"], cal["b"]) if cal else p_raw
    high, low = float(cfg.get("gate.proceed_threshold", 0.8)), float(cfg.get("gate.stop_threshold", 0.2))
    if p >= high:
        decision, tail = "proceed", f"at or above the proceed threshold ({high:g})"
    elif p <= low:
        decision, tail = "stop", f"at or below the stop threshold ({low:g})"
    else:
        decision, tail = "review", f"between the stop ({low:g}) and proceed ({high:g}) thresholds, so a person should decide"
    stands_out = ", ".join(flagged(qc)) or why
    return {**base, "decision": decision, "zone": "borderline", "decided_by": label,
            "p_proceed": round(p, 4), "p_raw": round(p_raw, 4), "calibrated": bool(cal),
            "confidence": round(max(p, 1 - p), 4), "backend_info": result.info,
            "reason": f"Borderline ({stands_out}). The decision model ({describe_backend(cfg, backend)}) puts "
                      f"the chance that it is fit to annotate at {p:.2f}, {tail}."}


def run_gate(app, qc: dict, backend: str | None = None, mode: str | None = None) -> dict:
    """Decide and record the decision against the assembly's SHA-256."""
    decision = decide(app.cfg, qc, backend, mode)
    record = {**decision,
              "thresholds": {"proceed": app.cfg.get("gate.proceed_threshold"), "stop": app.cfg.get("gate.stop_threshold")},
              "state_style": app.cfg.get("gate.state_style"),
              "stats": qc["stats"], "not_clear": qc.get("not_clear"), "hard_failures": qc["hard_failures"]}
    app.store.record_gate(qc["sha256"], app.session, decision["decision"], record)
    return decision


def brief(decision: dict) -> dict:
    """The compact view of a decision that goes back to the model."""
    out = {"status": "done", "decision": decision["decision"], "decided_by": decision["decided_by"],
           "reason": decision["reason"]}
    if decision.get("confidence") is not None:
        out["confidence"] = decision["confidence"]
    return out
