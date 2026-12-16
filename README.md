# asmgate

Bacterial reads to an annotated genome, with a quality gate in between, packaged as MCP tools
that a small open model running on a laptop can drive.

```
reads ──► assemble ──► assembly_qc ──► qc_gate ──► annotate
          (Shovill)    (stats vs       proceed /    (Prokka; refuses unless
                        species         stop /       the gate said proceed)
                        profile)        review
                                  run_mlst: any time after assembly
```

Three things make it usable with small models:

- **The tools carry the knowledge.** Six tools, few arguments, fixed choices, compact JSON
  results, and every error says how to fix the call.
- **The gate is enforced by the server, not by the model.** `annotate` checks that the exact
  file (by SHA-256) has a recorded `proceed`. A confused model cannot skip the gate.
- **Numbers are compared in code.** The decision model sees "N50 9 kb: EXTREME, lower than
  99.8% of reference genomes", not bare numbers it would have to compare itself.

It also includes a benchmark, so "is the small model good enough?" is a measurement.

---

## Install

Works on macOS (Apple Silicon and Intel), Linux and Windows Subsystem for Linux (WSL).

```bash
tar -xzf asmgate-0.1.1.tar.gz && cd asmgate      # or clone it, once it lives in a repository
./install.sh --with-atb                          # add --pull-model to download the model as well
```

The installer creates one conda environment (`asmgate`) with Shovill, Prokka, mlst and this
package, writes `~/asmgate-work/config.toml`, and runs `asmgate doctor`. Run `./install.sh --dry-run`
first to see what it would do. It needs conda, mamba or micromamba (`--with-miniforge` installs
Miniforge for you).

| Platform | What happens |
|---|---|
| Linux, WSL, Intel Mac | Native conda environment. |
| Apple Silicon Mac | The environment is built for Intel (`osx-64`) and runs under Rosetta 2, because Prokka's `tbl2asn` helper has no native arm64 build on bioconda. The installer checks for Rosetta. The model itself runs natively in Ollama. |
| Any, if conda cannot solve it | `./install.sh --docker` runs the three tools from the StaPH-B container images instead (Docker Desktop needed). |

Then three one-off steps:

```bash
# 1. The model server and the model (see "The model" below)
#    macOS: install the Ollama app; Linux/WSL: curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b

# 2. AllTheBacteria tables, used to build species profiles (about 2 GB)
atb fetch

# 3. Species profiles for the organisms you work with (seconds each)
conda activate asmgate
asmgate profile build "Staphylococcus aureus" "Escherichia coli" "Klebsiella pneumoniae"

asmgate doctor        # everything should now say ok
```

**Behind an SSL-intercepting proxy** (common on hospital networks): give conda, pip and curl
your organisation's CA bundle before installing (`conda config --set ssl_verify /path/ca.pem`,
`export PIP_CERT=/path/ca.pem CURL_CA_BUNDLE=/path/ca.pem SSL_CERT_FILE=/path/ca.pem`). Ollama
needs the same certificate in the system trust store to download models.

Two things the installer does because of such networks, both found on a hospital Mac:

- It builds the environment with conda when conda is present (`--conda mamba` chooses another
  program). mamba needs `ssl_verify` to be the full path of a certificate file that exists: a
  path starting with `~`, or the value `truststore`, stops it with "ssl_verify does not contain
  a valid file path" (reproduced with mamba 2.9). conda accepts those settings.
- It installs the Python dependencies with `pip --prefer-binary`. On Apple Silicon the
  environment's Python runs in Intel mode, and some packages no longer publish Intel-Mac builds
  (`cryptography` after 48.0.1). Without the option pip compiles them from source, which needs
  a Rust toolchain whose download the certificate inspection blocks.

`--with-atb` puts `atb` inside the environment (`<env>/bin/atb`), so it is on PATH whenever the
environment is active and asmgate finds it without any change to your shell start-up files.

**WSL:** keep reads and outputs in the Linux file system (`~/data`), not under `/mnt/c`.

---

## Use it

### Without a model driving (the baseline)

```bash
asmgate run --sample S1 --r1 S1_R1.fastq.gz --r2 S1_R2.fastq.gz --species "Staphylococcus aureus"
asmgate batch --manifest samples.tsv --out results/results.tsv    # columns: sample_id, r1, r2 [, species, expect]
```

Outputs land in `~/asmgate-work/runs/<sample>/`. The gate still applies; borderline cases use the
configured decision backend.

### With the local model driving

```bash
asmgate agent "Assemble /data/S1_R1.fastq.gz and /data/S1_R2.fastq.gz as sample S1 \
(Staphylococcus aureus), check the quality, annotate it if it passes, and tell me the ST." -v
```

The agent offers the model only the pipeline tools (plus two read-only AllTheBacteria tools,
`atb_mlst` and `atb_info`, when `atb` is installed), logs every turn to
`~/asmgate-work/logs/`, and flags numbers in the final answer that appear in no tool result.

### From another MCP client

The server is a normal stdio MCP server:

```bash
# Claude Code
claude mcp add asmgate -- /path/to/envs/asmgate/bin/asmgate-mcp
asmgate skill install --target .claude/skills      # the procedure, as a skill
```

```json
{ "mcpServers": { "asmgate": { "command": "/path/to/envs/asmgate/bin/asmgate-mcp" } } }
```

In `atb-ai-agent` (`main.py`), add it next to the existing servers and allow its tools:

```python
"asmgate": {"type": "stdio", "command": "/path/to/envs/asmgate/bin/asmgate-mcp", "args": []},
# and in allowed_tools:  'mcp__asmgate__*'
```

Assembly and annotation take minutes. A tool call waits up to `[server] max_wait_s`
(default one hour) and otherwise returns a job id for `job_status`. If your client gives up on
long tool calls, set `max_wait_s = 50`: the call then returns within that time and the model
polls with `job_status`. Jobs keep running if the client disconnects.

---

## The tools

| Tool | Arguments | Returns |
|---|---|---|
| `assemble` | `sample_id`, `r1`, `r2`, `species` (optional), `assembler` (`spades` / `skesa` / `megahit`) | path of the assembly, contig count, length, read depth |
| `assembly_qc` | `assembly`, `species` (optional) | statistics and worded findings against the species profile |
| `qc_gate` | `assembly`, `species` (optional) | `proceed`, `stop` or `review`, with the reason and who decided |
| `annotate` | `assembly`, `sample_id` (optional) | Prokka summary and file paths, or `refused` with the reason |
| `run_mlst` | `assembly` | scheme, ST, alleles, status |
| `job_status` | `job_id` | the finished result, or `running` |

When the species is not given, it is inferred from the MLST scheme. When it is given, MLST is
used as a cross-check: a confident match to a scheme of another genus is flagged (for the
schemes listed in mlst's scheme-to-species table). With a known species, Shovill is handed the
expected genome size, because its own estimate collapses on low-depth read sets.

---

## The gate

Three zones, cheapest first:

1. **Hard limit broken → stop.** AllTheBacteria's high-quality criteria (total length
   100 kb–15 Mb, at most 2,000 contigs, N50 at least 2,000; completeness ≥ 90% and
   contamination ≤ 5% if CheckM2 was run), plus two checks against the species profile: total
   length outside 0.5–1.5× the species median, or GC more than 5 points from it.
2. **Everything typical → proceed.** Length and GC inside the 1st–99th percentile of the
   species' high-quality genomes, contig count at or under the 95th, N50 at or over the 5th,
   and no more than 1% of the assembly in contigs with under half the typical read coverage.
   AllTheBacteria records GC as whole percentages (CheckM2 reports 0.33, not 0.328), so GC is
   compared at that rounding: the check sees a shift of about a point or more, not less.
3. **Anything else is borderline → decision backend.** It returns P(fit to annotate).
   At or above `proceed_threshold` (0.80) → proceed; at or below `stop_threshold` (0.20) →
   stop; in between, or no usable answer, → **review** by a person.

A model that is unreachable or fails never produces a pass; the case goes to review.
A person can overrule the gate for one file, and the model cannot:

```bash
asmgate override ~/asmgate-work/runs/S1/assembly-spades/contigs.fa --decision proceed --by your-name --reason "plasmid-rich isolate, checked"
asmgate run --assembly ~/asmgate-work/runs/S1/assembly-spades/contigs.fa     # now annotates
```

The override stands for that exact file, whatever the gate says when it runs again, until a
person changes it or withdraws it (`--decision clear`). `qc_gate` then reports the person's
decision as `decision` and the gate's own as `gate_decision`. A sample that is held has no
`annotation` folder; `asmgate run` ends with a `Result:` line that says what happened and why.

All thresholds are in `[gate]` and `[gate.rules]` (`asmgate config show`; `asmgate config init`
writes a commented starter file). The defaults are starting points to argue about. In
particular the 0.80 and 0.20 probability thresholds were chosen by hand, not derived from data:
they say "act only when the decision model is confident either way". `asmgate bench run
--calibrate` is how to check and set them for a given model.

### Decision backends (`[gate] backend`)

Only borderline cases reach a backend; clear passes and hard-limit failures are decided by code.
"OpenJev" is not a separate program here. `llm_logprobs` is the OpenJev *method* (read the
answer from token probabilities) run on whichever local model `[gate] model` names, or
`[llm] model` if that is empty: Qwen3.5 as recommended, Gemma 4 if that is what is installed.
`openjev_nli` is a fine-tuned OpenJev checkpoint; `jev` is TypeSafe's hosted model. Every
decision records which one made it (`decided_by`), and `asmgate doctor` prints it.

| Backend | What it is | Runs where | Status here |
|---|---|---|---|
| `llm_logprobs` (default) | The local model shown the options as A/B; the answer is read from the probability of the first output token. Nothing is generated. Asked twice with the options swapped and averaged, which cancels position bias. This is the method of the open "OpenJev" projects, done through Ollama so it works on a Mac or WSL. | laptop | Tested against a real Ollama server (API behaviour) and a scripted server (logic). Not yet run with Qwen3.5. |
| `llm_direct` | The same model asked for JSON with its own stated confidence. The usual comparison point. | laptop | Same. |
| `logreg` | Logistic regression on the four profile comparisons. The cheap baseline every model must beat. Fitted by `asmgate bench run`. | anywhere | Tested. |
| `laya` | [Laya](https://github.com/nandhakishorm/laya), an open 421M-parameter encoder that outputs a decision in one pass on CPU. Its own README says the base checkpoints are near chance until fine-tuned; `asmgate bench export-laya` writes the training files for `laya-train`. | laptop | Adapter written against Laya 0.4.1's source; not run (weights could not be downloaded here). |
| `jev` | TypeSafe's hosted Jev model through its `/systemone` endpoint (direct, OpenRouter or another gateway). Sends the worded QC summary, no sequence data, off the machine. | hosted | Adapter tested against a scripted server that follows the documented format; not run against the real service (no key). |
| `openjev_nli` | The `AlexWortega/openjev` fine-tuned cross-encoder checkpoints through `transformers`. | GPU, or slow on CPU | Written from the model card; not run. |
| `review` | No model; every borderline case goes to a person. | anywhere | Tested. |

`[gate] state_style = "raw"` shows the model bare numbers instead of worded findings. Use it
as the control condition: it measures how much the wording, rather than the model, is doing.

---

## The model

**Recommended: Qwen3.5 through Ollama.**

| Machine memory | Model | Download |
|---|---|---|
| 8 GB | `qwen3.5:4b` | about 3.3 GB |
| 16 GB (default) | `qwen3.5:9b` | about 6.6 GB |
| 32 GB or more, or a cluster GPU | `qwen3.5:27b` | about 17 GB |

Why this family:

- Apache-2.0 licence, tool calling supported, and thinking can be switched off (all three per
  the model cards). The probability readout needs the first output token to be the answer,
  which rules out models whose reasoning cannot be turned off (Ollama lists only low, medium
  and high for `gpt-oss:20b`, otherwise a good 16 GB option).
- The open OpenJev projects use Qwen3.5 backbones for the same readout, so the method is known
  to work on this family.
- One family spans 0.8B to 27B and beyond, so "what is the smallest model that is good enough"
  can be answered by changing one setting, on a laptop or on a cluster.

This is a recommendation from documentation, not from a measurement: no Qwen model could be
downloaded in the environment where this was built, and the roundups consulted publish no
tool-calling scores for it. The benchmark below is how to confirm or replace the choice.
`asmgate doctor` checks that the installed model calls a test tool and answers with a bare
letter.

Settings that matter (already the defaults): `num_ctx = 16384` (Ollama's usual default of 4096
is too small for tool use), `think = false`, `temperature = 0`. Thinking is off for speed; the
gate's readout always needs it off, but for the agent it is worth benchmarking both ways
(`--set llm.think=true`, and raise `agent.max_tokens` with it). On machines with under 24 GB
the agent asks Ollama to unload the model while Shovill or Prokka run, so the two do not fight
for memory. `[gate] model` can name a smaller model for the gate than for the agent.

Other servers: set `[llm] provider = "openai"` and `base_url` to any OpenAI-compatible endpoint
(llama.cpp server, LM Studio, vLLM on a cluster node). Ollama also documents pointing Claude
Code at a local model (`ANTHROPIC_BASE_URL=http://localhost:11434`), which would let
`atb-ai-agent` run on one unchanged; that path is untested here.

---

## Benchmarks

### 1. Gate benchmark, from AllTheBacteria

```bash
asmgate bench build --species "Staphylococcus aureus" "Escherichia coli" --pass 300 --fail 300 --out cases.jsonl
asmgate bench run --cases cases.jsonl --backends rules,logreg,llm_logprobs,llm_direct --out bench/ --calibrate
```

Each case is the cheap statistics a laptop computes in seconds (length, contigs, N50, GC). The
label is ATB's own high-quality verdict, which also used CheckM2 and sylph. So the question is
real: how well can cheap statistics plus a decision model recover a verdict that needed the
expensive tools? Half the cases fit the regression and the calibration; the other half are
scored. The report (`bench/summary.md`) gives, for all cases and for borderline cases only:

- **false proceed**: failed genomes let through, with a 95% interval (the costly, silent error);
- false stop, share sent to review, accuracy when a decision was made;
- AUROC and calibration error (ECE) of the model's probability; seconds per decision.

Things to know when reading it:

- Some ATB failures are invisible in these four numbers (for example a mixed sample that
  assembled cleanly). They set a floor on false proceeds that no backend here can beat without
  CheckM2 (`[qc] checkm2 = "on"`) or a read-level check.
- 300 cases per class give roughly ±3 points on a 5% error rate. Zero errors in 200 only shows
  the rate is under about 2%.
- Run `--mode model_only` to score a backend on every case, not just the borderline ones.
- Add `--set gate.state_style=raw` for the control condition.

### 2. Read sets with a known cause

ATB labels say that a genome failed, not why. To test known causes, damage read sets on purpose:

```bash
asmgate simulate reads --genome ref.fna --depth 40 --out sim/clean         # from any FASTA, e.g. an ATB assembly
asmgate simulate downsample --r1 a_R1.fastq.gz --r2 a_R2.fastq.gz --fraction 0.2 --out sim/low
asmgate simulate mix --r1 a_R1.fastq.gz --r2 a_R2.fastq.gz \
        --contaminant-r1 b_R1.fastq.gz --contaminant-r2 b_R2.fastq.gz --fraction 0.08 --out sim/contam
asmgate batch --manifest known_causes.tsv --out bench/known.tsv            # with an `expect` column
```

### 3. Agent benchmark: which model, with how much help

```bash
asmgate bench agent --tasks examples/tasks.example.jsonl \
        --models qwen3.5:4b,qwen3.5:9b --levels tools,tools+hints,tools+hints+skill --repeats 3 --out bench/agent
```

Each task is a request plus the expected outcome (gate decision, whether annotation ran, ST).
Tool levels: `tools` (bare tools), `tools+hints` (results say what to call next),
`tools+hints+skill` (plus the procedure in `src/asmgate/data/SKILL.md`). The report gives the
success rate, tasks passing every repeat, attempts to annotate past the gate (the server
refuses them, and counts them), invalid tool calls, answers containing numbers found in no
tool result, turns, tokens and model seconds. Assembly and annotation are cached, so only the
first run of each sample pays for them.

---

## What was and was not tested

Built and tested on Linux x86_64 with 2 cores and 8 GB (the closest thing to WSL available).
Not run on a Mac.

**Run for real**

- Shovill 1.1.0 (SPAdes 3.15.5), Prokka 1.14.6 and mlst 2.35.0, through the pipeline and
  through the MCP server, on reads simulated with ART from *S. aureus* NCTC 8325:

  | Read set | What happened |
  |---|---|
  | clean, 50× | proceed; annotated (2,619 CDS); ST8. Under 6 minutes end to end on 2 cores. |
  | clean, 20× | proceed; annotated; ST8 |
  | 8× | stopped: only 46 kb assembled. Without the species, Shovill itself fails at this depth, and the tool result says why and what to do. |
  | 8% *H. influenzae* reads | **review**: 1.4% of the assembly (6 contigs, 40 kb) at low coverage with 39% GC against 33% overall. Every other statistic looked typical. |
  | 15% *H. influenzae* reads | stopped: 1.66× the expected length |
  | *B. fragilis* labelled as *S. aureus* | stopped: 1.86× the expected length, GC 10 points off |

- The `atb` 0.22.1 binary for profile building, and its MCP server alongside this one in the
  agent, on ATB's small test tables.
- Ollama 0.40.1 for the API contract (chat, tool-call format, JSON-schema output, token
  probabilities, thinking flag, answer prefill, unloading), with a 135M-parameter test model.
  That model has no understanding of the task and a strong preference for answering "A";
  asking twice with the options swapped turned its two confident answers into 0.48, and the
  gate sent the case to review, which is the intended behaviour for an unreliable model.
- 101 automated tests plus one end-to-end test with the real tools (`pytest -m realtools`), on
  Python 3.13 with MCP SDK 2.3 and on Python 3.11 with MCP SDK 1.26.

**Not run**

- Any Qwen model, so nothing here says how well the recommended model performs. The agent
  loop was exercised with a scripted model and with the test model above.
- The real AllTheBacteria tables. The species profile behind the table above was a made-up
  stand-in, so those outcomes show that the mechanics work, not that the thresholds are right.
- The installer against real conda, macOS, Rosetta or the container images (previewed with
  `--dry-run` and run against a stand-in conda only). Current bioconda versions (Shovill 1.4,
  Prokka 1.15.6) were checked by reading their source for the options and messages relied on.
- CheckM2, Laya, the OpenJev checkpoints and the Jev service.

**First run on an Apple Silicon Mac (10 October 2026), fixed in 0.1.1**

- Installer: mamba rejected the machine's `ssl_verify` setting, and pip tried to compile
  `cryptography` for the Intel-mode Python. The installer now uses conda first and
  `pip --prefer-binary`. Shovill 1.4.2, Prokka 1.15.6 and mlst 2.33.1 then installed and passed
  `asmgate doctor`.
- A clean simulated 40x *S. aureus* genome was not passed by rule and was not annotated. The
  cause, reproduced with real Shovill on the same reads: AllTheBacteria stores GC as CheckM2
  reports it, in whole percentages, so the reference range is 33 from end to end, a measured
  32.8% falls outside it, and the genome is flagged EXTREME and sent to the decision model. GC
  is now compared at the reference's own rounding.
- `asmgate override` followed by `asmgate run` still did not annotate: running the gate again
  replaced the person's decision. An override now stands until a person changes it.
- The local model was Gemma 4 (the Qwen3.5 download was blocked by the network). How well
  Gemma 4 or Qwen3.5 decide borderline cases is still unmeasured.

**Known limit:** the gate sees assembly statistics, not reads. Contamination that barely
assembles (a few percent of reads) leaves little trace: the 8% case above was caught only by
the coverage of six small contigs. A read-level species check such as sylph, which
AllTheBacteria uses, is the proper fix and is not included.

---

## Layout

```
src/asmgate/
  server.py       the MCP server (6 tools)           agent.py      local-model agent loop
  steps.py        assemble / qc / gate / annotate     llm.py        Ollama + OpenAI-compatible client
  qc.py           statistics and worded findings      pipeline.py   the same pipeline, no model
  gate/           rules, backends, calibration        bench.py      gate and agent benchmarks
  profiles.py     species profiles from ATB           simulate.py   damaged read sets
  jobs.py         background jobs                     doctor.py     installation check
  data/SKILL.md   the procedure given to the model    data/config.example.toml
tests/            101 tests; stand-ins for the tools and a scripted model server
```

`pytest` runs everything without the real tools or a model. `pytest -m realtools` adds an
end-to-end run when Shovill, Prokka and mlst are installed.

No licence file is included yet; choose one before publishing (atb-cli is MIT).
