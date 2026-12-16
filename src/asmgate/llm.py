"""One small client for a local model server.

Two providers:
  ollama  Ollama's own API (/api/chat). Lets us set the context length, switch thinking
          off, constrain output to a JSON schema and read token probabilities.
  openai  Any OpenAI-compatible /chat/completions endpoint (llama.cpp server, LM Studio,
          vLLM, or a hosted gateway).

Tool calls come back in one shape regardless of provider:
  {"id": str, "name": str, "arguments": dict | None, "error": str | None}
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Config
from .tools import UserError


@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    # One entry per generated token: [(token_text, log_probability), ...] for the top candidates.
    top_logprobs: list[list[tuple[str, float]]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    done_reason: str = ""
    raw: dict = field(default_factory=dict)


def _parse_arguments(raw: Any) -> tuple[dict | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as err:
            return None, f"arguments are not valid JSON ({err.msg})"
        if isinstance(value, dict):
            return value, None
        return None, "arguments must be a JSON object"
    return None, "arguments must be a JSON object"


_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def extract_text_tool_calls(content: str, tool_names: set[str]) -> list[dict]:
    """Recover tool calls a small model wrote as text instead of as a structured call."""
    candidates = _TOOL_TAG.findall(content or "")
    if not candidates:
        stripped = (content or "").strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", stripped)
        if stripped.startswith("{") and stripped.endswith("}"):
            candidates = [stripped]
    calls = []
    for index, text in enumerate(candidates):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        inner = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = inner.get("name")
        arguments = inner.get("arguments", inner.get("parameters", {}))
        if isinstance(name, str) and name in tool_names:
            parsed, error = _parse_arguments(arguments)
            calls.append({"id": f"text-{index}", "name": name, "arguments": parsed, "error": error,
                          "recovered": True})
    return calls


class LLMClient:
    def __init__(self, cfg: Config, model: str | None = None):
        self.provider = str(cfg.get("llm.provider", "ollama")).lower()
        if self.provider not in {"ollama", "openai"}:
            raise UserError(f"llm.provider must be 'ollama' or 'openai', not '{self.provider}'")
        self.base_url = str(cfg.get("llm.base_url")).rstrip("/")
        self.model = model or str(cfg.get("llm.model"))
        self.num_ctx = int(cfg.get("llm.num_ctx", 16384))
        self.temperature = float(cfg.get("llm.temperature", 0.0))
        self.seed = cfg.get("llm.seed", 0)
        self.think = cfg.get("llm.think", False)
        self.keep_alive = cfg.get("llm.keep_alive", "10m")
        self.extra_body = dict(cfg.get("llm.extra_body") or {})
        key_env = str(cfg.get("llm.api_key_env") or "")
        self.api_key = os.environ.get(key_env, "") if key_env else ""
        self.timeout = float(cfg.get("llm.timeout_s", 900))
        self._send_think = True
        self._http = httpx.Client(timeout=httpx.Timeout(self.timeout, connect=10.0))

    def close(self) -> None:
        self._http.close()

    # -- transport -------------------------------------------------------------------
    def _post(self, path: str, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.base_url}{path}"
        try:
            response = self._http.post(url, json=body, headers=headers)
        except httpx.TimeoutException as err:
            raise UserError(f"The model server at {self.base_url} did not answer within {self.timeout:.0f}s.",
                            "Use a smaller model or raise llm.timeout_s.") from err
        except httpx.HTTPError as err:
            raise UserError(f"Cannot reach the model server at {self.base_url} ({err.__class__.__name__}).",
                            self._start_hint()) from err
        if response.status_code >= 400:
            try:
                payload = response.json()
                detail = payload.get("error", payload)
                if isinstance(detail, dict):
                    detail = detail.get("message", detail)
            except ValueError:
                detail = response.text
            raise _HTTPProblem(response.status_code, str(detail)[:500])
        try:
            return response.json()
        except ValueError as err:
            raise UserError(f"The model server returned something that is not JSON: {response.text[:200]}") from err

    def _start_hint(self) -> str:
        if self.provider == "ollama":
            return f"Start Ollama and fetch the model: `ollama serve` (or open the app), then `ollama pull {self.model}`."
        return "Start your model server and check llm.base_url (it should end in /v1)."

    # -- chat ------------------------------------------------------------------------
    def chat(self, messages: list[dict], *, tools: list[dict] | None = None, json_schema: dict | None = None,
             logprobs: int = 0, max_tokens: int | None = None, think: bool | None = None) -> ChatResult:
        """One model turn. `logprobs` = how many top candidates to return per generated token."""
        think = self.think if think is None else think
        started = time.time()
        try:
            if self.provider == "ollama":
                result = self._chat_ollama(messages, tools, json_schema, logprobs, max_tokens, think)
            else:
                result = self._chat_openai(messages, tools, json_schema, logprobs, max_tokens, think)
        except _HTTPProblem as problem:
            raise self._explain(problem) from problem
        result.latency_s = round(time.time() - started, 3)
        return result

    def _explain(self, problem: "_HTTPProblem") -> UserError:
        text = problem.detail.lower()
        if "not found" in text and "model" in text:
            return UserError(f"The model '{self.model}' is not available on the server.", self._start_hint())
        if "does not support tools" in text:
            return UserError(f"The model '{self.model}' does not support tool calling.",
                             "Choose a model with tool support, e.g. qwen3.5:9b.")
        return UserError(f"Model server error {problem.status}: {problem.detail}")

    def _chat_ollama(self, messages, tools, json_schema, logprobs, max_tokens, think) -> ChatResult:
        options: dict[str, Any] = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.seed is not None:
            options["seed"] = int(self.seed)
        if max_tokens:
            options["num_predict"] = int(max_tokens)
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                "options": options, "keep_alive": self.keep_alive}
        if tools:
            body["tools"] = tools
        if json_schema:
            body["format"] = json_schema
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = int(logprobs)
        if think is not None and self._send_think:
            body["think"] = bool(think)
        try:
            data = self._post("/api/chat", body)
        except _HTTPProblem as problem:
            # Models without a thinking mode reject the flag; drop it and carry on.
            if "think" in body and "think" in problem.detail.lower():
                self._send_think = False
                body.pop("think")
                data = self._post("/api/chat", body)
            else:
                raise
        message = data.get("message") or {}
        result = ChatResult(content=message.get("content") or "", thinking=message.get("thinking") or "",
                            prompt_tokens=int(data.get("prompt_eval_count") or 0),
                            completion_tokens=int(data.get("eval_count") or 0),
                            done_reason=str(data.get("done_reason") or ""), raw=data)
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function") or {}
            arguments, error = _parse_arguments(function.get("arguments"))
            result.tool_calls.append({"id": str(call.get("id") or f"call-{index}"), "name": str(function.get("name") or ""),
                                      "arguments": arguments, "error": error})
        for entry in data.get("logprobs") or []:
            top = [(str(item.get("token", "")), float(item.get("logprob", -99.0)))
                   for item in entry.get("top_logprobs") or []]
            if not top and "token" in entry:
                top = [(str(entry["token"]), float(entry.get("logprob", -99.0)))]
            result.top_logprobs.append(top)
        return result

    def _chat_openai(self, messages, tools, json_schema, logprobs, max_tokens, think) -> ChatResult:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                "temperature": self.temperature}
        if self.seed is not None:
            body["seed"] = int(self.seed)
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        if tools:
            body["tools"] = tools
        if json_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": json_schema, "strict": True}}
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = int(logprobs)
        if think is False and self._send_think:
            # Understood by llama.cpp and vLLM for Qwen-style templates; ignored elsewhere.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        body.update(self.extra_body)
        try:
            data = self._post("/chat/completions", body)
        except _HTTPProblem as problem:
            if "chat_template_kwargs" in body and "chat_template_kwargs" in problem.detail:
                self._send_think = False
                body.pop("chat_template_kwargs")
                data = self._post("/chat/completions", body)
            else:
                raise
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        result = ChatResult(content=message.get("content") or "",
                            thinking=message.get("reasoning_content") or message.get("reasoning") or "",
                            prompt_tokens=int(usage.get("prompt_tokens") or 0),
                            completion_tokens=int(usage.get("completion_tokens") or 0),
                            done_reason=str(choice.get("finish_reason") or ""), raw=data)
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function") or {}
            arguments, error = _parse_arguments(function.get("arguments"))
            result.tool_calls.append({"id": str(call.get("id") or f"call-{index}"), "name": str(function.get("name") or ""),
                                      "arguments": arguments, "error": error})
        for entry in ((choice.get("logprobs") or {}).get("content") or []):
            top = [(str(item.get("token", "")), float(item.get("logprob", -99.0)))
                   for item in entry.get("top_logprobs") or []]
            if not top and "token" in entry:
                top = [(str(entry["token"]), float(entry.get("logprob", -99.0)))]
            result.top_logprobs.append(top)
        return result

    # -- conversation bookkeeping (provider-specific message shapes) -----------------
    def assistant_message(self, result: ChatResult, calls: list[dict]) -> dict:
        if self.provider == "ollama":
            message: dict[str, Any] = {"role": "assistant", "content": result.content}
            if calls:
                message["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"] or {}}}
                                         for c in calls]
            return message
        message = {"role": "assistant", "content": result.content or None}
        if calls:
            message["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"] or {})}}
                                     for c in calls]
        return message

    def tool_message(self, call: dict, text: str) -> dict:
        if self.provider == "ollama":
            return {"role": "tool", "content": text, "tool_name": call["name"]}
        return {"role": "tool", "tool_call_id": call["id"], "content": text}

    # -- housekeeping ----------------------------------------------------------------
    def unload(self) -> bool:
        """Ask Ollama to free the model's memory now. No effect on other servers."""
        if self.provider != "ollama":
            return False
        try:
            self._post("/api/generate", {"model": self.model, "keep_alive": 0})
            return True
        except (UserError, _HTTPProblem):
            return False

    def list_models(self) -> list[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        path = "/api/tags" if self.provider == "ollama" else "/models"
        response = self._http.get(f"{self.base_url}{path}", headers=headers)
        response.raise_for_status()
        data = response.json()
        if self.provider == "ollama":
            return [str(item.get("name")) for item in data.get("models", [])]
        return [str(item.get("id")) for item in data.get("data", [])]


class _HTTPProblem(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def to_openai_tools(mcp_tools: list[dict]) -> list[dict]:
    """MCP tool descriptions -> the function-tool format both providers accept."""
    return [{"type": "function", "function": {"name": tool["name"], "description": tool.get("description", ""),
                                              "parameters": tool.get("input_schema") or {"type": "object", "properties": {}}}}
            for tool in mcp_tools]
