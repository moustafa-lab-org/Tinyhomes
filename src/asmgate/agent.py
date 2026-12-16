"""A lean agent loop: a local open model drives the MCP tools.

It connects to the asmgate MCP server (and, when installed, the AllTheBacteria `atb mcp`
server), offers the model only those tools, and logs every model turn and tool call. It is
deliberately small: no shell, no file editing, no web, so a small model has few ways to go
wrong and every run is comparable.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import Config
from .llm import LLMClient, extract_text_tool_calls, to_openai_tools
from .mcp_compat import result_is_error, result_text, timeout_value, tool_schema
from .tools import Tools, UserError, system_ram_gb

MINIMAL_PROMPT = (
    "You are a bioinformatics assistant. Use the tools to do what the user asks. "
    "Report only values that appear in tool results."
)
HEAVY_TOOLS = {"assemble", "annotate", "job_status"}
MAX_RESULT_CHARS = 6000


def skill_text() -> str:
    """The pipeline skill (procedure and judgement), without its front matter."""
    text = resources.files("asmgate").joinpath("data/SKILL.md").read_text(encoding="utf-8")
    if text.startswith("---"):
        text = text.split("---", 2)[2]
    return text.strip()


@dataclass
class AgentResult:
    final: str = ""
    stopped: str = ""               # answer | max_steps | loop | error
    error: str = ""
    model: str = ""
    turns: int = 0
    calls: list[dict] = field(default_factory=list)   # {name, arguments, ok, seconds, result}
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_seconds: float = 0.0
    tool_seconds: float = 0.0
    seconds: float = 0.0
    invalid_calls: int = 0
    recovered_calls: int = 0
    unverified_numbers: list[str] = field(default_factory=list)
    log_path: str = ""

    def summary(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "calls"} | {
            "tool_sequence": [call["name"] for call in self.calls]}


# -- checking the final answer against what the tools returned ---------------------------
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def _normalise(number: str) -> str:
    number = number.replace(",", "")
    if "." in number:
        number = number.rstrip("0").rstrip(".")
    return number


def unverified_numbers(final_text: str, evidence: str) -> list[str]:
    """Numbers in the final answer that appear nowhere in the request or the tool results.

    A cheap screen for made-up values, not proof either way: it looks at numbers of three or
    more digits and at decimals, and accepts any that match after removing thousands
    separators and trailing zeros.
    """
    known = {_normalise(match) for match in _NUMBER.findall(evidence)}
    missing = []
    for match in _NUMBER.findall(final_text):
        value = _normalise(match)
        digits = value.replace(".", "")
        if len(digits) < 3 and "." not in value:
            continue
        if value not in known and value not in missing:
            missing.append(value)
    return missing


class _Log:
    def __init__(self, path: Path | None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, **payload) -> None:
        if not self.path:
            return
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"t": round(time.time(), 3), "type": kind, **payload}, ensure_ascii=False) + "\n")


def server_specs(cfg: Config, extra_env: dict[str, str] | None = None) -> dict[str, StdioServerParameters]:
    """The MCP servers the agent starts: asmgate always, `atb mcp` when it is installed."""
    env = {**os.environ, "ASMGATE_HOME": str(cfg.home), **(extra_env or {})}
    if cfg.source:
        env.setdefault("ASMGATE_CONFIG", cfg.source)
    specs = {"asmgate": StdioServerParameters(command=sys.executable, args=["-m", "asmgate.server"], env=env)}
    wanted = str(cfg.get("agent.atb_mcp", "auto")).lower()
    atb = Tools(cfg).find(str(cfg.get("tools.atb", "atb")))
    if wanted == "on" and atb is None:
        raise UserError("agent.atb_mcp is 'on' but the atb program was not found.",
                        "Install atb-cli or set agent.atb_mcp = \"off\".")
    if atb is not None and wanted in {"auto", "on"}:
        args = ["mcp"]
        data_dir = str(cfg.get("tools.atb_data_dir") or "")
        if data_dir:
            args += ["--data-dir", str(Path(data_dir).expanduser())]
        specs["atb"] = StdioServerParameters(command=atb, args=args, env=dict(os.environ))
    return specs


async def run_agent(request: str, cfg: Config, *, model: str | None = None, use_skill: bool | None = None,
                    log_path: str | Path | None = None, server_env: dict[str, str] | None = None,
                    on_event=None) -> AgentResult:
    """Run one request to completion and return what happened."""
    started = time.time()
    log = _Log(Path(log_path) if log_path else None)
    client = LLMClient(cfg, model=model)
    result = AgentResult(model=client.model, log_path=str(log_path or ""))
    use_skill = bool(cfg.get("agent.use_skill", True)) if use_skill is None else use_skill
    max_steps = int(cfg.get("agent.max_steps", 14))
    max_tokens = int(cfg.get("agent.max_tokens", 1024))
    tool_timeout = float(cfg.get("server.max_wait_s", 3600)) + 120
    unload_mode = str(cfg.get("agent.unload_model_during_heavy_tools", "auto")).lower()
    unload = unload_mode == "always" or (unload_mode == "auto" and system_ram_gb() < 24)
    atb_allowed = set(cfg.get("agent.atb_tools") or [])
    evidence = [request]

    def emit(kind: str, **payload) -> None:
        log.write(kind, **payload)
        if on_event:
            on_event(kind, payload)

    async def connect(stack: AsyncExitStack) -> tuple[dict[str, ClientSession], list[dict], dict[str, str]]:
        sessions: dict[str, ClientSession] = {}
        tools: list[dict] = []
        owner: dict[str, str] = {}
        errlog = sys.stderr if os.environ.get("ASMGATE_DEBUG") else stack.enter_context(open(os.devnull, "w"))
        for name, spec in server_specs(cfg, server_env).items():
            try:
                read, write = await stack.enter_async_context(stdio_client(spec, errlog=errlog))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listed = await session.list_tools()
            except Exception as err:  # noqa: BLE001
                if name == "asmgate":
                    raise UserError(f"Could not start the asmgate MCP server: {err!r}",
                                    "Set ASMGATE_DEBUG=1 and run again to see the server's own messages.") from err
                emit("meta", note=f"MCP server '{name}' could not be started and was skipped: {err!r}")
                continue
            sessions[name] = session
            for tool in listed.tools:
                if (name == "atb" and tool.name not in atb_allowed) or tool.name in owner:
                    continue
                owner[tool.name] = name
                tools.append({"name": tool.name, "description": tool.description or "",
                              "input_schema": tool_schema(tool)})
        return sessions, tools, owner

    async def call_tool(sessions, owner, call: dict, repeats: int) -> tuple[bool, str, bool]:
        """Run one tool call. Returns (ok, result text, looping)."""
        if call["name"] not in owner:
            return False, json.dumps({"status": "error", "error": f"There is no tool named '{call['name']}'.",
                                      "fix": f"Use one of: {', '.join(sorted(owner))}."}), False
        if call.get("error") or call["arguments"] is None:
            return False, json.dumps({"status": "error", "error": f"Bad arguments: {call.get('error')}.",
                                      "fix": "Send the arguments as one JSON object matching the tool's parameters."}), False
        if repeats > 3 and call["name"] != "job_status":
            return False, json.dumps({"status": "error", "error": "This exact call was already made three times."}), True
        if unload and call["name"] in HEAVY_TOOLS:
            await asyncio.to_thread(client.unload)
        try:
            raw = await sessions[owner[call["name"]]].call_tool(
                call["name"], call["arguments"], read_timeout_seconds=timeout_value(tool_timeout))
        except Exception as err:  # noqa: BLE001
            return False, json.dumps({"status": "error",
                                      "error": f"Tool call failed: {err.__class__.__name__}: {str(err)[:300]}"}), False
        text = result_text(raw) or "{}"
        if result_is_error(raw):
            return False, json.dumps({"status": "error", "error": text[:800],
                                      "fix": "Check the argument names and values against the tool's parameters."}), False
        return True, text, False

    async def drive(stack: AsyncExitStack) -> None:
        sessions, tools, owner = await connect(stack)
        tool_defs = to_openai_tools(tools)
        emit("meta", model=client.model, provider=client.provider, use_skill=use_skill,
             servers=list(sessions), tools=[tool["name"] for tool in tools], request=request)
        system = skill_text() if use_skill else MINIMAL_PROMPT
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        seen_calls: dict[str, int] = {}
        nudged = False

        for turn in range(1, max_steps + 1):
            result.turns = turn
            reply = await asyncio.to_thread(client.chat, messages, tools=tool_defs, max_tokens=max_tokens)
            result.prompt_tokens += reply.prompt_tokens
            result.completion_tokens += reply.completion_tokens
            result.llm_seconds += reply.latency_s
            calls = reply.tool_calls
            if not calls:
                calls = extract_text_tool_calls(reply.content, set(owner))
                result.recovered_calls += len(calls)
            emit("llm", turn=turn, content=reply.content,
                 tool_calls=[{"name": c["name"], "arguments": c["arguments"], "error": c.get("error")} for c in calls],
                 prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                 seconds=reply.latency_s)

            if not calls:
                if reply.content.strip():
                    result.final, result.stopped = reply.content.strip(), "answer"
                    return
                if nudged:
                    result.stopped, result.error = "error", "the model returned an empty reply twice"
                    return
                nudged = True
                messages.append({"role": "assistant", "content": ""})
                messages.append({"role": "user", "content": "Continue: call the next tool, or give the final answer."})
                continue

            messages.append(client.assistant_message(reply, calls))
            looping = False
            for call in calls:
                signature = json.dumps([call["name"], call["arguments"]], sort_keys=True, default=str)
                seen_calls[signature] = seen_calls.get(signature, 0) + 1
                tool_started = time.time()
                ok, text, loop_now = await call_tool(sessions, owner, call, seen_calls[signature])
                looping = looping or loop_now
                seconds = round(time.time() - tool_started, 2)
                result.tool_seconds += seconds
                if not ok:
                    result.invalid_calls += 1
                if len(text) > MAX_RESULT_CHARS:
                    text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
                evidence.append(text)
                result.calls.append({"name": call["name"], "arguments": call["arguments"], "ok": ok,
                                     "seconds": seconds, "result": text})
                emit("tool", turn=turn, name=call["name"], arguments=call["arguments"], ok=ok,
                     seconds=seconds, result=text)
                messages.append(client.tool_message(call, text))
            if looping:
                result.stopped, result.error = "loop", "the model repeated the same tool call"
                return
        result.stopped = "max_steps"
        result.error = f"no final answer within {max_steps} model turns"

    try:
        async with AsyncExitStack() as stack:
            # Errors are handled inside the `async with`: the MCP client runs in a task group,
            # and anything escaping it would arrive wrapped in an ExceptionGroup.
            try:
                await drive(stack)
            except UserError as err:
                result.stopped, result.error = "error", f"{err.message} {err.fix}".strip()
            except Exception as err:  # noqa: BLE001
                result.stopped, result.error = "error", f"{err.__class__.__name__}: {str(err)[:300]}"
    except Exception as err:  # noqa: BLE001 - a shutdown problem must not lose the run record
        if not result.stopped:
            result.stopped, result.error = "error", f"{err.__class__.__name__}: {str(err)[:300]}"
    finally:
        client.close()

    result.unverified_numbers = unverified_numbers(result.final, "\n".join(evidence)) if result.final else []
    result.seconds = round(time.time() - started, 2)
    result.llm_seconds = round(result.llm_seconds, 2)
    result.tool_seconds = round(result.tool_seconds, 2)
    emit("final", **result.summary())
    return result
