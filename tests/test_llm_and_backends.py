"""The model client and the decision backends, against a scripted model server."""
from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import typical_lengths, write_assembly
from mock_llm import MockLLM

from asmgate import gate, qc
from asmgate.config import load_config
from asmgate.gate import backends
from asmgate.llm import LLMClient, extract_text_tool_calls, to_openai_tools
from asmgate.tools import UserError

SPECIES = "Staphylococcus aureus"


def config(url: str, provider: str = "ollama", **extra):
    overrides = {"llm.provider": provider, "llm.base_url": url if provider == "ollama" else url + "/v1",
                 "llm.model": "mock-model", "llm.timeout_s": 10}
    overrides.update(extra)
    return load_config(overrides=overrides)


def top(p_a: float, p_b: float, filler: str = "The"):
    """One token position with the given probabilities on 'A' and 'B'."""
    rest = max(1e-9, 1 - p_a - p_b)
    return [("A", math.log(max(p_a, 1e-9))), ("B", math.log(max(p_b, 1e-9))), (filler, math.log(rest))]


# -- client: requests and replies ----------------------------------------------------
def test_ollama_request_and_tool_call_parsing(home):
    def responder(body):
        return {"tool_calls": [{"name": "run_mlst", "arguments": {"assembly": "/x.fa"}}]}

    with MockLLM(responder) as server:
        client = LLMClient(config(server.url))
        tools = to_openai_tools([{"name": "run_mlst", "description": "d", "input_schema": {"type": "object"}}])
        reply = client.chat([{"role": "user", "content": "hi"}], tools=tools, max_tokens=50)
        sent = server.requests[-1]
    assert sent["_path"] == "/api/chat" and sent["stream"] is False and sent["think"] is False
    assert sent["options"] == {"temperature": 0.0, "num_ctx": 16384, "seed": 0, "num_predict": 50}
    assert sent["tools"][0]["function"]["name"] == "run_mlst"
    assert reply.tool_calls == [{"id": "call_0", "name": "run_mlst", "arguments": {"assembly": "/x.fa"}, "error": None}]
    assert reply.prompt_tokens == 100 and reply.completion_tokens == 10
    call = reply.tool_calls[0]
    assert client.assistant_message(reply, [call])["tool_calls"][0]["function"]["arguments"] == {"assembly": "/x.fa"}
    assert client.tool_message(call, "{}") == {"role": "tool", "content": "{}", "tool_name": "run_mlst"}


def test_openai_compatible_request_and_reply(home, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-token")

    def responder(body):
        return {"tool_calls": [{"name": "run_mlst", "arguments": {"assembly": "/x.fa"}}], "top": [top(0.7, 0.2)]}

    with MockLLM(responder) as server:
        client = LLMClient(config(server.url, "openai", **{"llm.api_key_env": "MY_KEY"}))
        reply = client.chat([{"role": "user", "content": "hi"}], logprobs=5, max_tokens=4,
                            json_schema={"type": "object"})
        sent = server.requests[-1]
        assert client.list_models() == ["mock-model"]
    assert sent["_path"] == "/v1/chat/completions" and sent["_auth"] == "Bearer secret-token"
    assert sent["max_tokens"] == 4 and sent["logprobs"] is True and sent["top_logprobs"] == 5
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["response_format"]["type"] == "json_schema"
    call = reply.tool_calls[0]
    assert call["arguments"] == {"assembly": "/x.fa"} and call["id"] == "call_0"
    assert reply.top_logprobs[0][0][0] == "A"
    message = client.assistant_message(reply, [call])
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"assembly": "/x.fa"}
    assert client.tool_message(call, "{}") == {"role": "tool", "tool_call_id": "call_0", "content": "{}"}


def test_bad_tool_arguments_are_flagged_not_raised(home):
    def responder(body):
        return {"tool_calls": [{"name": "assemble", "arguments": {}, "raw": '{"r1": "/a", '}]}

    with MockLLM(responder) as server:
        reply = LLMClient(config(server.url, "openai")).chat([{"role": "user", "content": "go"}])
    call = reply.tool_calls[0]
    assert call["arguments"] is None and "not valid JSON" in call["error"]


def test_models_without_thinking_get_a_second_try(home):
    seen = []

    def responder(body):
        seen.append("think" in body)
        if "think" in body:
            return {"status": 400, "error": '"mock-model" does not support thinking'}
        return {"content": "ok"}

    with MockLLM(responder) as server:
        client = LLMClient(config(server.url))
        assert client.chat([{"role": "user", "content": "a"}]).content == "ok"
        assert client.chat([{"role": "user", "content": "b"}]).content == "ok"
    assert seen == [True, False, False]          # learned after the first refusal


def test_errors_are_explained(home):
    with MockLLM(lambda body: {"status": 404, "error": "model 'mock-model' not found"}) as server:
        with pytest.raises(UserError) as err:
            LLMClient(config(server.url)).chat([{"role": "user", "content": "x"}])
        assert "not available" in err.value.message and "ollama pull mock-model" in err.value.fix
    with MockLLM(lambda body: {"status": 400, "error": "registry/mock-model does not support tools"}) as server:
        with pytest.raises(UserError) as err:
            LLMClient(config(server.url)).chat([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
        assert "tool calling" in err.value.message
    with pytest.raises(UserError) as err:
        LLMClient(config("http://127.0.0.1:9")).chat([{"role": "user", "content": "x"}])
    assert "Cannot reach the model server" in err.value.message and "ollama serve" in err.value.fix


def test_unload_only_talks_to_ollama(home):
    with MockLLM(lambda body: {"content": ""}) as server:
        assert LLMClient(config(server.url)).unload() is True
        assert server.requests[-1] == {"model": "mock-model", "keep_alive": 0, "_path": "/api/generate", "_auth": ""}
        assert LLMClient(config(server.url, "openai")).unload() is False


def test_tool_calls_written_as_text_are_recovered():
    names = {"assemble", "qc_gate"}
    tagged = 'Sure.\n<tool_call>\n{"name": "qc_gate", "arguments": {"assembly": "/a.fa"}}\n</tool_call>'
    assert extract_text_tool_calls(tagged, names)[0]["arguments"] == {"assembly": "/a.fa"}
    fenced = '```json\n{"name": "assemble", "parameters": {"sample_id": "S1"}}\n```'
    assert extract_text_tool_calls(fenced, names)[0]["name"] == "assemble"
    assert extract_text_tool_calls('{"name": "rm_rf", "arguments": {}}', names) == []     # not one of our tools
    assert extract_text_tool_calls("The assembly has 67 contigs.", names) == []
    assert extract_text_tool_calls('{"decision": "proceed"}', names) == []


# -- probability readout -------------------------------------------------------------
def test_letter_mass_handles_spacing_and_punctuation():
    mass = backends.letter_mass([(" A", math.log(0.5)), ("a", math.log(0.1)), ("B.", math.log(0.2)),
                                 ("Apple", math.log(0.1)), ("\n", math.log(0.1))])
    assert mass["A"] == pytest.approx(0.6) and mass["B"] == pytest.approx(0.2)
    p_a, total = backends.read_option_probability([[("\n", -0.01)], top(0.6, 0.3)], 0.5)   # answer on the 2nd token
    assert p_a == pytest.approx(0.6 / 0.9) and total == pytest.approx(0.9)
    assert backends.read_option_probability([top(0.1, 0.1)], 0.5)[0] is None                # too little mass
    assert backends.read_option_probability([], 0.5) == (None, 0.0)


@pytest.fixture()
def borderline(app, tmp_path):
    return qc.run_qc(app, write_assembly(tmp_path / "frag.fa", [9000] * 300 + [1000] * 100), SPECIES)


def test_logprobs_backend_symmetrises_over_option_order(home, borderline):
    def responder(body):
        prompt = body["messages"][-1]["content"]
        proceed_is_a = "A = proceed" in prompt
        # a model that leans 'proceed' at 0.8, plus a 0.1 pull towards whatever is listed first
        return {"top": [top(0.9, 0.1) if proceed_is_a else top(0.3, 0.7)]}

    with MockLLM(responder) as server:
        cfg = config(server.url)
        result = backends.llm_logprobs(cfg, borderline)
        first, second = server.requests[-2], server.requests[-1]
    assert result.p == pytest.approx((0.9 + 0.7) / 2)
    assert result.info["calls"] == 2 and [r["method"] for r in result.info["readings"]] == ["first_token"] * 2
    assert first["logprobs"] is True and first["top_logprobs"] == 20 and first["think"] is False
    assert first["options"]["num_predict"] == 4
    assert "A = proceed" in first["messages"][1]["content"] and "A = stop" in second["messages"][1]["content"]
    assert "EXTREME, more fragmented than" in first["messages"][1]["content"]
    assert "TYPICAL, UNUSUAL and EXTREME" in first["messages"][0]["content"]


def test_logprobs_backend_falls_back_to_prefill_then_gives_up(home, borderline):
    def chatty(body):
        if body["messages"][-1]["role"] == "assistant":        # the prefilled retry
            assert body["messages"][-1]["content"] == "The answer is letter"
            return {"top": [[(" A", math.log(0.2)), (" B", math.log(0.7)), (" C", math.log(0.1))]]}
        return {"top": [top(0.05, 0.05)]}                      # starts with "The ..." instead of a letter

    with MockLLM(chatty) as server:
        result = backends.llm_logprobs(config(server.url, **{"gate.symmetrize": False}), borderline)
    assert result.p == pytest.approx(0.2 / 0.9) and result.info["readings"][0]["method"] == "prefill"
    assert result.info["calls"] == 2

    with MockLLM(lambda body: {"content": "A"}) as server:      # server sends no probabilities at all
        result = backends.llm_logprobs(config(server.url), borderline)
    assert result.p is None and "no usable token probabilities" in result.note
    with MockLLM(lambda body: {"top": [top(0.01, 0.01)]}) as server:
        result = backends.llm_logprobs(config(server.url), borderline)
    assert result.p is None and "did not answer with A or B" in result.note


def test_raw_state_style_hides_the_comparisons(home, borderline):
    with MockLLM(lambda body: {"top": [top(0.5, 0.5)]}) as server:
        backends.llm_logprobs(config(server.url, **{"gate.state_style": "raw"}), borderline)
        prompt = server.requests[-1]["messages"][1]["content"]
        system = server.requests[-1]["messages"][0]["content"]
    assert "UNUSUAL" not in prompt and "EXTREME" not in prompt and "TYPICAL" not in system
    assert "Total length: 2,800,000 bp" in prompt and "Contigs: 400" in prompt and SPECIES in prompt


def test_direct_backend(home, borderline):
    answers = iter([
        {"content": json.dumps({"reason": "badly fragmented", "decision": "stop", "confidence": 0.9})},
        {"content": '```json\n{"reason": "fine", "decision": "proceed", "confidence": 85}\n```'},
        {"content": "I think it is fine."},
        {"content": json.dumps({"reason": "x", "decision": "maybe", "confidence": 0.9})},
    ])
    with MockLLM(lambda body: next(answers)) as server:
        cfg = config(server.url)
        stop = backends.llm_direct(cfg, borderline)
        sent = server.requests[-1]
        proceed = backends.llm_direct(cfg, borderline)
        prose = backends.llm_direct(cfg, borderline)
        maybe = backends.llm_direct(cfg, borderline)
    assert stop.p == pytest.approx(0.1) and stop.info["model_reason"] == "badly fragmented"
    assert sent["format"]["properties"]["decision"]["enum"] == ["proceed", "stop"]
    assert proceed.p == pytest.approx(0.85)                    # 85 read as 85%
    assert prose.p is None and "not the requested JSON" in prose.note
    assert maybe.p is None and "maybe" in maybe.note


def test_full_gate_with_the_model_backend(home, borderline, app):
    with MockLLM(lambda body: {"top": [top(0.97, 0.03) if "A = proceed" in body["messages"][-1]["content"]
                                       else top(0.03, 0.97)]}) as server:
        cfg = config(server.url)
        decision = gate.decide(cfg, borderline, backend="llm_logprobs")
    assert decision["decision"] == "proceed" and decision["decided_by"] == "llm_logprobs:mock-model"
    assert decision["p_proceed"] == pytest.approx(0.97) and decision["zone"] == "borderline"
    assert "contigs unusual" in decision["reason"] or "contigs extreme" in decision["reason"]


def test_separate_gate_model(home, borderline):
    with MockLLM(lambda body: {"top": [top(0.5, 0.5)]}) as server:
        backends.llm_logprobs(config(server.url, **{"gate.model": "tiny-gate-model"}), borderline)
        assert server.requests[-1]["model"] == "tiny-gate-model"


# -- logistic regression, Jev, optional packages -------------------------------------
def test_logreg_backend(home, borderline, app, tmp_path):
    assert backends.logreg(app.cfg, borderline).p is None                      # no model fitted yet
    features = backends.logreg_features(borderline)
    assert len(features) == 4 and features[1] > 2                              # log2(400 / 48) contigs
    path = backends.logreg_model_path(app.cfg)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1], "weights": [0, -1.0, 1.0, 0], "bias": 0.0}))
    p = backends.logreg(app.cfg, borderline).p
    assert 0 < p < 0.01                                                        # many contigs, low N50 -> unfit
    no_profile = qc.run_qc(app, write_assembly(tmp_path / "x.fa", typical_lengths()), "Unknown species")
    assert backends.logreg(app.cfg, no_profile).p is None


class _JevHandler(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, self.headers.get("Authorization"), body))
        payload = json.dumps({"model": "jev-1.13.0", "answers": {"fit": {"type": "noul", "noul": 0.12}},
                              "usage": {"input_tokens": 180, "output_tokens": 0}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_jev_adapter_speaks_the_systemone_format(home, borderline, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JevHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        cfg = load_config(overrides={"jev.base_url": base})
        assert backends.jev(cfg, borderline).p is None                         # no key: declines, sends nothing
        assert _JevHandler.seen == []
        monkeypatch.setenv("JEV_API_KEY", "k-123")
        result = backends.jev(cfg, borderline)
        path, auth, body = _JevHandler.seen[-1]
        assert result.p == pytest.approx(0.12) and result.info["prompt_tokens"] == 180
        assert path == "/v1/systemone" and auth == "Bearer k-123" and body["model"] == "jev-1.13.0"
        assert body["questions"] == {"fit": {"type": "noul", "instructions": backends.gate_state.STATEMENT}}
        assert isinstance(body["state"], str) and "EXTREME" in body["state"]
        cfg = load_config(overrides={"jev.base_url": base, "jev.noul_criteria": "on"})
        backends.jev(cfg, borderline)
        assert set(_JevHandler.seen[-1][2]["questions"]["fit"]["criteria"]) == {"true", "false"}
    finally:
        server.shutdown()
        server.server_close()


def test_optional_backends_decline_politely_when_not_installed(home, borderline, app):
    import importlib.util

    if importlib.util.find_spec("laya") is None:
        assert "not installed" in backends.laya(app.cfg, borderline).note
    if importlib.util.find_spec("transformers") is None:
        assert "not installed" in backends.openjev_nli(app.cfg, borderline).note
    assert backends.review(app.cfg, borderline).p is None
    assert backends.backend_label(app.cfg, "llm_logprobs") == "llm_logprobs:qwen3.5:9b"
    assert backends.backend_label(app.cfg, "jev") == "jev:jev-1.13.0"
    assert backends.backend_label(app.cfg, "logreg") == "logreg"
