# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Reasoning-effort tiering: backbone payload + agentic wiring.

Covers the cost fix for deepseek-v4.1-flash via OpenRouter (Mode C):
routine retrieval judgments run at "low" effort instead of the provider
default ("high"), and judgment calls get output headroom so thinking
cannot truncate the verdict (finish_reason=length, empty body).

Zero network. Pure unit tests.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from superlocalmemory.core.config import LLMConfig
from superlocalmemory.llm.backbone import LLMBackbone
from superlocalmemory.retrieval import agentic
from superlocalmemory.retrieval.agentic import AgenticRetriever


def _openrouter() -> LLMBackbone:
    return LLMBackbone(LLMConfig(provider="openrouter",
                                 model="deepseek/deepseek-v4.1-flash",
                                 api_key="sk-or-test"))


def _mock_engine(results) -> MagicMock:
    engine = MagicMock()
    engine.recall_facts.return_value = results
    return engine


def _facts(n: int, score: float):
    from superlocalmemory.storage.models import AtomicFact
    return [(AtomicFact(fact_id=f"f{i}", memory_id="m0",
                        content=f"content {i}"), score)
            for i in range(n)]


class TestBackboneReasoningEffort:
    def test_absent_by_default(self):
        _, _, payload = _openrouter()._build_openai("hi", "sys", 512, 0.0)
        assert "reasoning" not in payload

    def test_explicit_low(self):
        _, _, payload = _openrouter()._build_openai(
            "hi", "sys", 512, 0.0, reasoning_effort="low")
        assert payload["reasoning"] == {"effort": "low"}

    def test_unknown_effort_dropped(self):
        _, _, payload = _openrouter()._build_openai(
            "hi", "sys", 512, 0.0, reasoning_effort="turbo")
        assert "reasoning" not in payload

    def test_env_fallback_and_arg_precedence(self):
        bb = _openrouter()
        with patch.dict(os.environ, {"SLM_REASONING_EFFORT": "low"}):
            assert bb._resolve_reasoning_effort(None) == "low"
            # Explicit arg wins over env (conventional precedence).
            assert bb._resolve_reasoning_effort("high") == "high"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLM_REASONING_EFFORT", None)
            assert bb._resolve_reasoning_effort(None) == ""
            assert bb._resolve_reasoning_effort("low") == "low"

    def test_env_unknown_dropped(self):
        with patch.dict(os.environ, {"SLM_REASONING_EFFORT": "turbo"}):
            assert _openrouter()._resolve_reasoning_effort(None) == ""

    def test_openai_direct_excluded(self):
        bb = LLMBackbone(LLMConfig(provider="openai", model="gpt-4.1-mini",
                                   api_key="sk-test"))
        _, _, payload = bb._build_openai("hi", "sys", 512, 0.0,
                                         reasoning_effort="low")
        assert "reasoning" not in payload

    def test_anthropic_untouched(self):
        bb = LLMBackbone(LLMConfig(provider="anthropic",
                                   model="claude-sonnet-4-6",
                                   api_key="sk-ant-test"))
        _, _, payload = bb._build_anthropic("hi", "sys", 512, 0.0)
        assert "reasoning" not in payload


class TestAgenticWiring:
    def _drive_to_sufficiency(self, llm) -> AgenticRetriever:
        # Score 0.5: avoids both fast paths, forces the LLM check.
        engine = _mock_engine(_facts(5, 0.5))
        retriever = AgenticRetriever()
        retriever.retrieve("query", "default", engine, llm=llm, top_k=20)
        return retriever

    def test_sufficiency_uses_low_effort_with_headroom(self):
        llm = MagicMock()
        llm.is_available = True
        llm.generate.return_value = MagicMock(
            text='{"is_sufficient": true}')
        self._drive_to_sufficiency(llm)
        _, kwargs = llm.generate.call_args
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["max_tokens"] == 512

    def test_refine_stays_default_with_headroom(self):
        # Refinement is open-ended generation: provider default until
        # round-2 lift is measured high-vs-low. 1024 headroom because
        # thinking bills against max_tokens (unbilled unless used).
        llm = MagicMock()
        llm.is_available = True
        llm.generate.side_effect = [
            MagicMock(text='{"is_sufficient": false}'),
            MagicMock(text='["better query"]'),
            MagicMock(text='["better query"]'),
        ]
        engine = MagicMock()
        engine.recall_facts.side_effect = [
            _facts(3, 0.4), _facts(3, 0.4), _facts(3, 0.4),
        ]
        AgenticRetriever().retrieve(
            "query", "default", engine, llm=llm, top_k=20)
        refine_kwargs = llm.generate.call_args_list[-1][1]
        assert "reasoning_effort" not in refine_kwargs
        assert refine_kwargs["max_tokens"] == 1024

    def test_routine_effort_constant(self):
        assert agentic._ROUTINE_EFFORT == "low"

    def test_sufficiency_log_carries_explicit_effort(self, monkeypatch, caplog):
        """The unparseable-verdict debug line must name the call-site
        effort (the backbone request line remains authoritative)."""
        import logging
        monkeypatch.delenv("SLM_REASONING_EFFORT", raising=False)
        llm = MagicMock()
        llm.is_available = True
        llm.generate.return_value = MagicMock(text="gibberish no json")
        engine = MagicMock()
        from superlocalmemory.storage.models import AtomicFact
        engine.recall_facts.return_value = [
            (AtomicFact(fact_id=f"f{i}", memory_id="m0",
                        content=f"content {i}"), 0.5)
            for i in range(5)
        ]
        with caplog.at_level(logging.DEBUG, logger="superlocalmemory.retrieval.agentic"):
            AgenticRetriever().retrieve("query", "default", engine, llm=llm, top_k=20)
        assert "effort=low" in caplog.text

    def test_backbone_logs_resolved_effort(self, monkeypatch, caplog):
        """Single source of truth: generate() logs exactly what it sends."""
        import logging
        from unittest.mock import patch as _patch
        monkeypatch.delenv("SLM_REASONING_EFFORT", raising=False)
        bb = _openrouter()
        with _patch.object(LLMBackbone, "_send",
                           return_value={"choices": [{"message": {"content": "x"}}]}):
            with caplog.at_level(logging.DEBUG, logger="superlocalmemory.llm.backbone"):
                bb.generate("hi", system="sys", max_tokens=32,
                            reasoning_effort="low")
        assert "reasoning_effort='low'" in caplog.text


class TestConfigDefault:
    def test_llmconfig_default_unset(self):
        # "" = today's wire behavior (no key sent, provider default).
        assert LLMConfig().reasoning_effort == ""

    def test_for_mode_round_trip(self):
        from superlocalmemory.core.config import SLMConfig
        from superlocalmemory.storage.models import Mode
        default = SLMConfig.for_mode(Mode.C)
        assert default.llm.reasoning_effort == ""
        tiered = SLMConfig.for_mode(Mode.C, llm_reasoning_effort="low")
        assert tiered.llm.reasoning_effort == "low"

    def test_backbone_honours_config_default(self):
        # End to end through generate(): the instance injects its config
        # default; direct _resolve calls must pass it explicitly.
        bb = LLMBackbone(LLMConfig(provider="openrouter",
                                   model="deepseek/deepseek-v4.1-flash",
                                   api_key="sk-or-test",
                                   reasoning_effort="low"))
        seen = {}
        orig_build = LLMBackbone._build_request

        def spy(self, *a, **k):
            seen["effort"] = k.get("reasoning_effort")
            return orig_build(self, *a, **k)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLM_REASONING_EFFORT", None)
            with patch.object(LLMBackbone, "_build_request", spy):
                with patch.object(LLMBackbone, "_send",
                                   return_value={"choices": [{"message": {"content": "x"}}]}):
                    bb.generate("hi", system="sys", max_tokens=32)
        assert seen["effort"] == "low"

    def test_precedence_arg_env_config(self):
        resolve = LLMBackbone._resolve_reasoning_effort
        with patch.dict(os.environ, {"SLM_REASONING_EFFORT": "low"}):
            assert resolve("high", "medium") == "high"
            assert resolve(None, "medium") == "low"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLM_REASONING_EFFORT", None)
            assert resolve(None, "medium") == "medium"
            assert resolve(None, "") == ""


class TestConfigSetCli:
    """Operator path: slm config set llm.reasoning_effort."""

    def test_set_persists_and_loads(self, tmp_path, monkeypatch):
        import json
        from argparse import Namespace

        from superlocalmemory.cli.commands import cmd_config
        from superlocalmemory.core.config import SLMConfig
        monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
        cmd_config(Namespace(action="set", key="llm.reasoning_effort",
                             value="low", json=False))
        cfg_file = tmp_path / "config.json"
        raw = json.loads(cfg_file.read_text())
        assert raw["llm"]["reasoning_effort"] == "low"
        # Fresh dirs default to Mode A (no LLM); flip to C so the loader
        # routes through the cloud LLM branch carrying the new key.
        raw["mode"] = "c"
        cfg_file.write_text(json.dumps(raw))
        assert SLMConfig.load(cfg_file).llm.reasoning_effort == "low"

    def test_invalid_rejected(self, tmp_path, monkeypatch):
        from argparse import Namespace

        from superlocalmemory.cli.commands import cmd_config
        monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
        with pytest.raises(SystemExit) as exc:
            cmd_config(Namespace(action="set", key="llm.reasoning_effort",
                                 value="turbo", json=False))
        assert exc.value.code == 1

    def test_cli_set_reaches_outgoing_request(self, tmp_path, monkeypatch):
        """Operator path, end to end: `slm config set` -> config.json ->
        loader -> backbone -> the bytes handed to the transport."""
        import json
        from argparse import Namespace

        from superlocalmemory.cli.commands import cmd_config
        from superlocalmemory.core.config import SLMConfig
        monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
        monkeypatch.delenv("SLM_REASONING_EFFORT", raising=False)
        cmd_config(Namespace(action="set", key="llm.reasoning_effort",
                             value="low", json=False))
        cfg_file = tmp_path / "config.json"
        raw = json.loads(cfg_file.read_text())
        raw["mode"] = "c"
        raw["llm"] = {**raw.get("llm", {}), "provider": "openrouter",
                      "model": "deepseek/deepseek-v4.1-flash",
                      "api_key": "sk-or-test"}
        cfg_file.write_text(json.dumps(raw))

        llm_cfg = SLMConfig.load(cfg_file).llm
        captured: list = []
        with patch.object(LLMBackbone, "_send", _ok_send(captured)):
            LLMBackbone(llm_cfg).generate("hi", system="s", max_tokens=64)
        assert len(captured) == 1
        assert captured[0]["reasoning"] == {"effort": "low"}


def _ok_send(captured: list):
    """A fake ``_send`` that records every outgoing payload and answers 'yes'."""
    def fake_send(self, url, headers, payload):
        captured.append(payload)
        return {"choices": [{"message": {"content": '{"is_sufficient": true}'}}]}
    return fake_send


class TestValueReachesOutgoingRequest:
    """The tier must arrive in the bytes the provider receives, not just in
    a helper's return value. These patch the transport (``_send``) and read
    the payload it was handed."""

    def _generate(self, config_effort: str | None, **gen_kw) -> dict:
        cfg = LLMConfig(provider="openrouter",
                        model="deepseek/deepseek-v4.1-flash",
                        api_key="sk-or-test",
                        reasoning_effort=config_effort or "")
        captured: list = []
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLM_REASONING_EFFORT", None)
            with patch.object(LLMBackbone, "_send", _ok_send(captured)):
                LLMBackbone(cfg).generate("hi", system="sys", max_tokens=64,
                                          **gen_kw)
        assert len(captured) == 1
        return captured[0]

    def test_config_default_low_is_on_the_wire(self):
        assert self._generate("low")["reasoning"] == {"effort": "low"}

    def test_unset_sends_no_reasoning_key(self):
        assert "reasoning" not in self._generate(None)

    def test_env_reaches_the_wire(self):
        cfg = LLMConfig(provider="openrouter", model="m", api_key="k")
        captured: list = []
        with patch.dict(os.environ, {"SLM_REASONING_EFFORT": "medium"}):
            with patch.object(LLMBackbone, "_send", _ok_send(captured)):
                LLMBackbone(cfg).generate("hi", system="s", max_tokens=64)
        assert captured[0]["reasoning"] == {"effort": "medium"}

    def test_explicit_arg_beats_config_on_the_wire(self):
        payload = self._generate("low", reasoning_effort="high")
        assert payload["reasoning"] == {"effort": "high"}

    def test_openai_direct_never_gets_the_key(self):
        cfg = LLMConfig(provider="openai", model="gpt-4.1-mini",
                        api_key="sk-test", reasoning_effort="low")
        captured: list = []
        with patch.object(LLMBackbone, "_send", _ok_send(captured)):
            LLMBackbone(cfg).generate("hi", system="s", max_tokens=64)
        assert "reasoning" not in captured[0]

    def test_sufficiency_verdict_request_carries_low_and_headroom(self):
        # End to end: AgenticRetriever -> real LLMBackbone -> transport.
        cfg = LLMConfig(provider="openrouter",
                        model="deepseek/deepseek-v4.1-flash",
                        api_key="sk-or-test")
        captured: list = []
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLM_REASONING_EFFORT", None)
            with patch.object(LLMBackbone, "_send", _ok_send(captured)):
                AgenticRetriever().retrieve(
                    "query", "default", _mock_engine(_facts(5, 0.5)),
                    llm=LLMBackbone(cfg), top_k=20)
        verdict = captured[0]
        assert verdict["reasoning"] == {"effort": "low"}
        assert verdict["max_tokens"] == 512


class TestChatStreamCarriesEffort:
    """Dashboard chat streams direct to the provider; the tier must be in
    that streamed request too."""

    def test_openrouter_stream_payload_has_reasoning(self):
        import asyncio

        from superlocalmemory.server.routes import chat

        captured: dict = {}

        class _Resp:
            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"ok"}}]}'
                yield "data: [DONE]"

        class _CM:
            async def __aenter__(self):
                return _Resp()

            async def __aexit__(self, *exc):
                return False

        def fake_astream_json(method, url, payload, **kwargs):
            captured["payload"] = payload
            return _CM()

        async def run() -> list[str]:
            out = []
            async for tok in chat._stream_openai_compat(
                [{"role": "user", "content": "q"}],
                "deepseek/deepseek-v4.1-flash", "sk-or-test", "",
                "openrouter", reasoning_effort="low",
            ):
                out.append(tok)
            return out

        with patch.object(chat.outbound_http, "astream_json", fake_astream_json):
            assert asyncio.run(run()) == ["ok"]
        assert captured["payload"]["reasoning"] == {"effort": "low"}

    def test_non_openrouter_stream_ignores_effort(self):
        import asyncio

        from superlocalmemory.server.routes import chat

        captured: dict = {}

        class _Resp:
            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                yield "data: [DONE]"

        class _CM:
            async def __aenter__(self):
                return _Resp()

            async def __aexit__(self, *exc):
                return False

        def fake_astream_json(method, url, payload, **kwargs):
            captured["payload"] = payload
            return _CM()

        async def run() -> None:
            async for _ in chat._stream_openai_compat(
                [{"role": "user", "content": "q"}], "gpt-4.1-mini",
                "sk-test", "", "openai", reasoning_effort="low",
            ):
                pass

        with patch.object(chat.outbound_http, "astream_json", fake_astream_json):
            asyncio.run(run())
        assert "reasoning" not in captured["payload"]
