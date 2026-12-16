"""The same pipeline with no language model driving it: the baseline, and the batch runner.

assemble -> assembly_qc -> qc_gate -> (annotate only on 'proceed') -> mlst
"""
from __future__ import annotations

import time

from . import steps
from .tools import UserError


def _safe(step: str, call):
    try:
        return call()
    except UserError as err:
        return {**err.as_dict(), "step": step}


def run_pipeline(app, *, sample_id: str = "", r1: str = "", r2: str = "", assembly: str = "",
                 species: str = "", assembler: str = "", do_mlst: bool = True, on_step=None) -> dict:
    """Run one sample end to end. Give reads (r1, r2) or an existing assembly."""
    started = time.time()
    out: dict = {"sample_id": sample_id, "species_given": species or None, "annotated": False}

    def note(name: str, result: dict) -> dict:
        out[name] = result
        if on_step:
            on_step(name, result)
        return result

    if assembly:
        path = assembly
    else:
        assembled = note("assemble", _safe("assemble", lambda: steps.run_sync(
            steps.assemble(app, sample_id, r1, r2, assembler, species, wait_s=None))))
        if assembled.get("status") != "done":
            out.update(outcome="failed", failed_step="assemble", seconds=round(time.time() - started, 1))
            return out
        path = assembled["assembly"]
    out["assembly"] = path

    qc = note("assembly_qc", _safe("assembly_qc", lambda: steps.assembly_qc(app, path, species)))
    if qc.get("status") != "done":
        out.update(outcome="failed", failed_step="assembly_qc", seconds=round(time.time() - started, 1))
        return out
    decision = note("qc_gate", _safe("qc_gate", lambda: steps.qc_gate(app, path, species)))
    if decision.get("status") != "done":
        out.update(outcome="failed", failed_step="qc_gate", seconds=round(time.time() - started, 1))
        return out
    out["decision"] = decision["decision"]          # what counts: a person's override, else the gate
    if "gate_decision" in decision:
        out["gate_decision"] = decision["gate_decision"]
        out["overruled_by"] = decision["decided_by"]

    if do_mlst and app.tools.available("mlst"):
        note("run_mlst", _safe("run_mlst", lambda: steps.mlst(app, path)))

    if decision["decision"] == "proceed":
        annotated = note("annotate", _safe("annotate", lambda: steps.run_sync(
            steps.annotate(app, path, sample_id, wait_s=None))))
        out["annotated"] = annotated.get("status") == "done"
        if not out["annotated"]:
            out.update(outcome="failed", failed_step="annotate", seconds=round(time.time() - started, 1))
            return out
    out.update(outcome="annotated" if out["annotated"] else f"held:{decision['decision']}",
               seconds=round(time.time() - started, 1))
    return out
