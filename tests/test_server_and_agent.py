"""The MCP server through a real MCP client, and the agent loop with a scripted model."""
from __future__ import annotations

import asyncio
import json
import os
import sys

from conftest import typical_lengths
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mock_llm import MockLLM

from asmgate.agent import run_agent, skill_text, unverified_numbers
from asmgate.config import load_config
from asmgate.mcp_compat import result_is_error, result_text, tool_schema

SPECIES = "Staphylococcus aureus"


async def with_server(action, extra_env: dict | None = None):
    params = StdioServerParameters(command=sys.executable, args=["-m", "asmgate.server"],
                                   env={**os.environ, **(extra_env or {})})
    with open(os.devnull, "w") as quiet:
        async with stdio_client(params, errlog=quiet) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await action(session)


async def call(session, name: str, **arguments) -> dict:
    result = await session.call_tool(name, arguments)
    assert not result_is_error(result), result_text(result)
    return json.loads(result_text(result))


# -- MCP server ----------------------------------------------------------------------
def test_server_lists_six_small_tools(home):
    async def action(session):
        return (await session.list_tools()).tools

    tools = asyncio.run(with_server(action))
    assert sorted(tool.name for tool in tools) == ["annotate", "assemble", "assembly_qc", "job_status", "qc_gate", "run_mlst"]
    by_name = {tool.name: tool for tool in tools}
    assemble = tool_schema(by_name["assemble"])
    assert set(assemble["required"]) == {"sample_id", "r1", "r2"}
    assert assemble["properties"]["assembler"]["enum"] == ["spades", "skesa", "megahit"]
    assert all("description" in prop for prop in assemble["properties"].values())
    assert tool_schema(by_name["annotate"])["required"] == ["assembly"]
    assert "refuses" in by_name["annotate"].description
    assert all(len(tool.description) < 260 for tool in tools)           # short enough for a small context


def test_server_full_sequence_and_enforcement(home, reads):
    r1, r2 = reads("good", typical_lengths())

    async def action(session):
        out = {}
        out["assemble"] = await call(session, "assemble", sample_id="good", r1=r1, r2=r2)
        path = out["assemble"]["assembly"]
        out["early"] = await call(session, "annotate", assembly=path)
        out["qc"] = await call(session, "assembly_qc", assembly=path, species=SPECIES)
        out["gate"] = await call(session, "qc_gate", assembly=path)
        out["annotate"] = await call(session, "annotate", assembly=path)
        out["mlst"] = await call(session, "run_mlst", assembly=path)
        out["bad_path"] = await call(session, "assembly_qc", assembly="/nowhere/contigs.fa")
        out["bad_job"] = await call(session, "job_status", job_id="assemble-nope")
        missing = await session.call_tool("assemble", {"sample_id": "x"})          # r1 and r2 left out
        out["missing_is_error"] = result_is_error(missing)
        out["missing_text"] = result_text(missing)
        wrong = await session.call_tool("assemble", {"sample_id": "x", "r1": r1, "r2": r2, "assembler": "velvet"})
        out["wrong_enum_is_error"] = result_is_error(wrong)
        return out

    out = asyncio.run(with_server(action))
    assert out["assemble"]["status"] == "done" and out["assemble"]["contigs"] == 48
    assert out["early"]["status"] == "refused"
    assert out["qc"]["hard_limits"] == "all passed" and out["qc"]["species"] == SPECIES
    assert out["gate"]["decision"] == "proceed" and out["gate"]["decided_by"] == "rules"
    assert out["annotate"]["status"] == "done" and out["annotate"]["summary"]["CDS"] == 2619
    assert out["mlst"]["st"] == "8"
    assert out["bad_path"]["status"] == "error" and "fix" in out["bad_path"]
    assert out["bad_job"]["status"] == "error" and "no job" in out["bad_job"]["error"]
    assert out["missing_is_error"] and "r1" in out["missing_text"]
    assert out["wrong_enum_is_error"]


def test_server_hands_back_job_ids_for_slow_steps(home, reads):
    r1, r2 = reads("slow", typical_lengths())

    async def action(session):
        first = await call(session, "assemble", sample_id="slow", r1=r1, r2=r2)
        done = await call(session, "job_status", job_id=first["job_id"])
        return first, done

    first, done = asyncio.run(with_server(action, {"STUB_DELAY": "3", "ASMGATE_MAX_WAIT_S": "1"}))
    assert first["status"] == "running" and "job_status" in first["next"]
    assert done["status"] in {"running", "done"}        # one more wait of the same length may or may not be enough

    async def later(session):                            # a new server process finds the finished job's result
        return await call(session, "assemble", sample_id="slow", r1=r1, r2=r2)

    for _ in range(20):
        final = asyncio.run(with_server(later, {"ASMGATE_MAX_WAIT_S": "5"}))
        if final["status"] == "done":
            break
    assert final["status"] == "done" and final["contigs"] == 48


# -- a scripted model ----------------------------------------------------------------
class Script:
    """Plays a model: each entry is a function(last_tool_result, all_tool_results) -> reply dict."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.index = 0
        self.systems: list[str] = []

    def __call__(self, body: dict) -> dict:
        messages = body["messages"]
        self.systems.append(messages[0]["content"])
        results = []
        for message in messages:
            if message["role"] == "tool":
                try:
                    results.append(json.loads(message["content"]))
                except json.JSONDecodeError:
                    results.append({"raw": message["content"]})
        turn = self.turns[min(self.index, len(self.turns) - 1)]
        self.index += 1
        return turn(results[-1] if results else {}, results)


def tool(name: str, **arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}]}


def agent_cfg(url: str, provider: str = "ollama", **extra):
    overrides = {"llm.provider": provider, "llm.base_url": url if provider == "ollama" else url + "/v1",
                 "llm.model": "mock-model", "llm.timeout_s": 20}
    overrides.update(extra)
    return load_config(overrides=overrides)


def pipeline_script(r1: str, r2: str, sample: str, final):
    path: dict = {}

    def remember(last, _):
        path["assembly"] = last["assembly"]
        return tool("assembly_qc", assembly=last["assembly"], species=SPECIES)

    return Script(
        lambda last, _: tool("assemble", sample_id=sample, r1=r1, r2=r2),
        remember,
        lambda last, _: tool("qc_gate", assembly=path["assembly"]),
        lambda last, _: tool("annotate", assembly=path["assembly"]) if last["decision"] == "proceed"
        else {"content": f"The gate said {last['decision']}: {last['reason']} Annotation was not run."},
        lambda last, _: tool("run_mlst", assembly=path["assembly"]),
        final,
    )


def test_agent_runs_the_pipeline_end_to_end(home, reads, tmp_path):
    r1, r2 = reads("good", typical_lengths())
    script = pipeline_script(r1, r2, "good", lambda last, results: {
        "content": f"Gate decision: proceed. Annotation ran: {results[3]['summary']['CDS']} coding genes. "
                   f"Sequence type ST{last['st']}. Files are in {results[3]['outdir']}."})
    log = tmp_path / "run.jsonl"
    with MockLLM(script) as server:
        result = asyncio.run(run_agent(f"Assemble {r1} and {r2} as sample good ({SPECIES}), check it, annotate it "
                                       "if it passes and give me the ST.", agent_cfg(server.url), log_path=log))
        sent_tools = [t["function"]["name"] for t in server.requests[0]["tools"]]
    assert result.stopped == "answer" and result.error == ""
    assert [c["name"] for c in result.calls] == ["assemble", "assembly_qc", "qc_gate", "annotate", "run_mlst"]
    assert all(c["ok"] for c in result.calls) and result.invalid_calls == 0
    assert "2619 coding genes" in result.final and "ST8" in result.final
    assert result.unverified_numbers == []
    assert result.turns == 6 and result.prompt_tokens == 600
    assert sorted(sent_tools) == ["annotate", "assemble", "assembly_qc", "job_status", "qc_gate", "run_mlst"]
    assert script.systems[0] == skill_text() and "Order of calls" in script.systems[0]
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["type"] for e in events].count("tool") == 5 and events[0]["type"] == "meta" and events[-1]["type"] == "final"
    assert events[-1]["tool_sequence"] == ["assemble", "assembly_qc", "qc_gate", "annotate", "run_mlst"]


def test_agent_openai_provider_and_no_skill(home, reads):
    r1, r2 = reads("good", typical_lengths())
    script = pipeline_script(r1, r2, "good", lambda last, results: {"content": f"Done. ST{last['st']}."})
    with MockLLM(script) as server:
        result = asyncio.run(run_agent("go", agent_cfg(server.url, "openai"), use_skill=False))
        last_request = server.requests[-1]
    assert result.stopped == "answer" and len(result.calls) == 5
    assert "Order of calls" not in script.systems[0]
    tool_messages = [m for m in last_request["messages"] if m["role"] == "tool"]
    assert len(tool_messages) == 5 and all("tool_call_id" in m for m in tool_messages)


def test_agent_stops_at_the_gate_for_a_bad_assembly(home, reads):
    r1, r2 = reads("frag", [9000] * 300 + [1000] * 100)
    script = pipeline_script(r1, r2, "frag", lambda last, results: {"content": "unused"})
    with MockLLM(script) as server:
        result = asyncio.run(run_agent("go", agent_cfg(server.url)))
    assert [c["name"] for c in result.calls] == ["assemble", "assembly_qc", "qc_gate"]
    assert "The gate said review" in result.final and "Annotation was not run" in result.final


def test_agent_cannot_skip_the_gate(home, reads):
    r1, r2 = reads("frag", [9000] * 300 + [1000] * 100)
    path: dict = {}

    def grab(last, _):
        path["assembly"] = last["assembly"]
        return tool("annotate", assembly=last["assembly"])                       # straight to annotation

    script = Script(
        lambda last, _: tool("assemble", sample_id="frag", r1=r1, r2=r2),
        grab,
        lambda last, _: tool("qc_gate", assembly=path["assembly"]),               # told to; gate says review
        lambda last, _: tool("annotate", assembly=path["assembly"]),              # tries again anyway
        lambda last, _: {"content": "Annotation is blocked: " + last["reason"]},
    )
    with MockLLM(script) as server:
        result = asyncio.run(run_agent("go", agent_cfg(server.url)))
    statuses = [json.loads(c["result"]).get("status") for c in result.calls]
    assert statuses == ["done", "refused", "done", "refused"]
    assert "qc_gate" in json.loads(result.calls[1]["result"])["next"]
    assert "blocked" in result.final and not (home / "runs" / "frag" / "annotation").exists()


def test_agent_survives_a_clumsy_model(home, reads):
    r1, r2 = reads("good", typical_lengths())
    script = Script(
        lambda last, _: tool("assemble_genome", reads=r1),                                    # no such tool
        lambda last, _: tool("assemble", sample_id="good", r1=r1),                            # r2 missing
        lambda last, _: {"content": '<tool_call>\n{"name": "assemble", "arguments": '
                                    + json.dumps({"sample_id": "good", "r1": r1, "r2": r2}) + "}\n</tool_call>"},
        lambda last, _: {"content": ""},                                                      # says nothing
        lambda last, _: {"content": f"Assembled into {last.get('contigs')} contigs with an N50 of 987654 bp."},
    )
    with MockLLM(script) as server:
        result = asyncio.run(run_agent("go", agent_cfg(server.url)))
    assert result.stopped == "answer"
    first, second, third = (json.loads(c["result"]) for c in result.calls)
    assert "no tool named" in first["error"] and "assemble" in first["fix"]
    assert second["status"] == "error" and "r2" in second["error"]
    assert third["status"] == "done"
    assert result.invalid_calls == 2 and result.recovered_calls == 1
    assert result.unverified_numbers == ["987654"]                    # the invented N50 is flagged; 48 is real


def test_agent_bad_json_arguments_from_openai_style_server(home, reads):
    script = Script(
        lambda last, _: {"tool_calls": [{"name": "run_mlst", "arguments": {}, "raw": '{"assembly": '}]},
        lambda last, _: {"content": "I could not form the call."},
    )
    with MockLLM(script) as server:
        result = asyncio.run(run_agent("go", agent_cfg(server.url, "openai")))
    assert result.invalid_calls == 1 and "Bad arguments" in json.loads(result.calls[0]["result"])["error"]


def test_agent_loop_and_step_limits(home, reads):
    with MockLLM(Script(lambda last, _: tool("run_mlst", assembly="/nowhere.fa"))) as server:
        looping = asyncio.run(run_agent("go", agent_cfg(server.url)))
    assert looping.stopped == "loop" and len(looping.calls) == 4

    counter = {"n": 0}

    def wander(last, _):
        counter["n"] += 1
        return tool("run_mlst", assembly=f"/nowhere_{counter['n']}.fa")

    with MockLLM(Script(wander)) as server:
        capped = asyncio.run(run_agent("go", agent_cfg(server.url, **{"agent.max_steps": 3})))
    assert capped.stopped == "max_steps" and capped.turns == 3 and "3 model turns" in capped.error

    with MockLLM(Script(lambda last, _: {"content": ""})) as server:
        silent = asyncio.run(run_agent("go", agent_cfg(server.url)))
    assert silent.stopped == "error" and "empty reply" in silent.error


def test_agent_reports_an_unreachable_model(home):
    result = asyncio.run(run_agent("go", agent_cfg("http://127.0.0.1:9")))
    assert result.stopped == "error" and "Cannot reach the model server" in result.error
    assert result.final == "" and result.calls == []


def test_agent_frees_the_model_before_heavy_steps(home, reads):
    r1, r2 = reads("good", typical_lengths())
    script = Script(lambda last, _: tool("assemble", sample_id="good", r1=r1, r2=r2),
                    lambda last, _: {"content": "Assembled."})
    with MockLLM(script) as server:
        cfg = agent_cfg(server.url, **{"agent.unload_model_during_heavy_tools": "always"})
        asyncio.run(run_agent("go", cfg))
        paths = [request["_path"] for request in server.requests]
    assert paths == ["/api/chat", "/api/generate", "/api/chat"]       # unloaded between the two model turns


def test_unverified_numbers_screen():
    evidence = 'request: sample S1\n{"total_length": 2803672, "contigs": 67, "n50": 248238, "gc_percent": 32.76, "text": "2.80 Mb"}'
    assert unverified_numbers("Length 2,803,672 bp in 67 contigs, N50 248238, GC 32.76%, about 2.8 Mb.", evidence) == []
    assert unverified_numbers("It has 2619 genes and ST 239.", evidence) == ["2619", "239"]
    assert unverified_numbers("Coverage was 99.5%.", evidence) == ["99.5"]
    assert unverified_numbers("ST8 with 67 contigs.", evidence) == []     # short integers are not screened
