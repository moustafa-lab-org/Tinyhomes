---
name: asmgate-pipeline
description: Take bacterial paired-end reads to an annotated genome with the asmgate tools (assemble, assembly_qc, qc_gate, annotate, run_mlst). Use when asked to assemble, quality-check, type or annotate a bacterial isolate.
---
# Assembly, quality gate, annotation

You run a bacterial genome pipeline by calling tools. The tools do the science; you choose the
next call and report what came back.

## Order of calls

1. `assemble` with the sample name and the two read files (R1 and R2).
2. `assembly_qc` with the assembly path that `assemble` returned.
3. `qc_gate` with the same assembly path.
4. Only if the gate decision is `proceed`: `annotate` with the same assembly path.
5. `run_mlst` with the assembly path, when the user asks for the sequence type (ST). It is
   allowed any time after assembly, whatever the gate said.

If the user already has an assembly file, start at step 2.

## Rules

- Call one tool at a time and read its result before the next call.
- Copy file paths exactly from the user's message or from a tool result. Never make up a path.
- Pass `species` (to `assemble`, `assembly_qc` and `qc_gate`) only when the user stated the
  species. Otherwise leave it empty; the tools work it out.
- A result with `"status": "running"` is not finished. Call `job_status` with its `job_id`.
- A result with `"status": "error"` or `"failed"` has a `fix` line. Follow it once. If the
  same step fails again, stop and report the error.
- If the gate decision is `stop` or `review`, do not call `annotate`. If `annotate` answers
  `"refused"`, do not retry it. Only a person can override the gate.
- When a result has a `next` line, do what it says.

## Final answer

Keep it short and factual:

- the gate decision and its reason, in one sentence;
- whether annotation ran, and where its files are;
- the values the user asked for (ST, number of genes, total length), copied from tool results.

Do not state any number or name that is not in a tool result. If a step was not done, say so.

## Reading the results

- Gate decisions: `proceed` = fit to annotate; `stop` = the assembly broke a limit or looks
  contaminated, mixed, incomplete or the wrong species; `review` = borderline, a person must decide.
- When a person has overruled the gate for a file, `qc_gate` reports the person's decision as
  `decision` (and the gate's own as `gate_decision`). Follow `decision`, and say in your answer
  that a person overruled the gate.
- In the QC findings, TYPICAL, UNUSUAL and EXTREME compare this assembly with high-quality
  genomes of the same species. They were computed by code. Repeat them; do not re-judge them.
- MLST status: PERFECT = exact match to a known ST; NOVEL = every allele matches exactly but the
  combination has no ST yet; MIXED = more than one allele at a locus (often a mixed sample);
  MISSING = at least one locus was not found; OK = inexact allele matches; BAD = poor matches;
  NONE = no allele matched (no scheme fits this organism).
- AllTheBacteria tools, when present: `atb_mlst` (with `species` and `sequence_type`) lists
  genomes of the same ST in the public collection; `atb_info` gives the record for one sample
  accession. Use them only when the user asks how the isolate compares with public genomes.
