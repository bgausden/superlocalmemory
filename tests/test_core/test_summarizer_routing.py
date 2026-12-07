# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""LLM call-path unification: legacy direct-POST routes via LLMBackbone.

- core.Summarizer._call_llm must delegate to the backbone, preserving
  temperature 0.3 and tight timeouts (20s cloud / 30s local), with
  fail-open heuristic fallback (including backbone's "" on refusals).
- The model id is never invented. A configured model is passed through
  unchanged; a provider with an empty model makes no request at all and
  falls back to the heuristic, so a model id from another provider can
  never reach the wire (an Ollama tag at OpenAI, an OpenRouter slug in
  Azure's deployment URL path).
- server chat streaming keeps its direct-POST path (progressive tokens)
  but must carry the resolved reasoning tier on OpenRouter and nothing
  elsewhere.

Sync tests only; the async streamer is driven with asyncio.run so no
pytest-asyncio plugin is required.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from superlocalmemory.core.config import LLMConfig
from superlocalmemory.core.summarizer import Summarizer

_SUMMARY_LOGGER = "superlocalmemory.core.summarizer"


def _cfg(mode="c", **llm_kw):
    base = dict(provider="openrouter",
                model="deepseek/deepseek-v4.1-flash", api_key="sk-or-test")
    base.update(llm_kw)
    return SimpleNamespace(mode=mode, llm=LLMConfig(**base))


class TestSummarizerRouting:
    def test_openrouter_delegates_with_legacy_contracts(self):
        seen = {}

        class FakeBackbone:
            def __init__(self, cfg):
                seen["model"] = cfg.model
                seen["timeout"] = cfg.timeout_seconds
                seen["provider"] = cfg.provider

            def generate(self, prompt, max_tokens=200, temperature=0.0,
                         attempts=None):
                seen["max_tokens"] = max_tokens
                seen["temperature"] = temperature
                seen["attempts"] = attempts
                return "summary text"

        with patch("superlocalmemory.llm.backbone.LLMBackbone", FakeBackbone):
            out = Summarizer(_cfg()).summarize_cluster(
                [{"content": "Alpha happened. Beta followed."}])
        assert out == "summary text"
        assert seen["temperature"] == 0.3
        assert seen["max_tokens"] == 150
        assert seen["timeout"] == 20.0
        # Store path: one attempt, never retries against a provider that is down.
        assert seen["attempts"] == 1
        assert seen["model"] == "deepseek/deepseek-v4.1-flash"

    def test_unconfigured_openrouter_model_uses_heuristic_and_sends_nothing(self):
        constructed = []

        class FakeBackbone:
            def __init__(self, cfg):
                constructed.append(cfg)

            def generate(self, *a, **k):
                raise AssertionError("no LLM call without a configured model")

        with patch("superlocalmemory.llm.backbone.LLMBackbone", FakeBackbone), \
                patch.object(Summarizer, "_call_llm") as call_llm:
            out = Summarizer(SimpleNamespace(
                mode="c",
                llm=LLMConfig(provider="openrouter", model="",
                              api_key="sk-or-test"))).summarize_cluster(
                [{"content": "Something happened. Indeed it did."}])
        # No backbone, no call, no foreign id (the old fallback sent the
        # free Llama slug — a model and a bill the user never chose).
        assert constructed == []
        assert not call_llm.called
        assert "Something happened." in out

    def test_unconfigured_ollama_model_uses_heuristic_and_sends_nothing(self):
        constructed = []

        class FakeBackbone:
            def __init__(self, cfg):
                constructed.append(cfg)

            def generate(self, *a, **k):
                raise AssertionError("no LLM call without a configured model")

        with patch("superlocalmemory.llm.backbone.LLMBackbone", FakeBackbone), \
                patch.object(Summarizer, "_call_llm") as call_llm:
            out = Summarizer(_cfg(mode="b", provider="ollama", model="",
                                  api_key="")).summarize_cluster(
                [{"content": "Local event occurred. All good."}])
        # The old fallback silently substituted the "llama3.1:8b" tag.
        assert constructed == []
        assert not call_llm.called
        assert "Local event occurred." in out

    @pytest.mark.parametrize("mode,provider,model,timeout", [
        ("b", "ollama", "llama3.1:8b", 30.0),
        ("c", "openrouter", "openai/gpt-6-luna", 20.0),
    ])
    def test_configured_model_passes_through_unchanged(
            self, mode, provider, model, timeout):
        seen = {}

        class FakeBackbone:
            def __init__(self, cfg):
                seen.update(model=cfg.model, timeout=cfg.timeout_seconds,
                            provider=cfg.provider)

            def generate(self, *a, **k):
                return "s"

        with patch("superlocalmemory.llm.backbone.LLMBackbone", FakeBackbone):
            out = Summarizer(_cfg(mode=mode, provider=provider, model=model,
                                  api_key="")).summarize_cluster(
                [{"content": "Alpha happened. Beta followed."}])
        assert out == "s"
        assert seen == {"model": model, "timeout": timeout, "provider": provider}

    @pytest.mark.parametrize(
        "provider", ["openai", "anthropic", "azure", "ollama", "openrouter"])
    def test_empty_model_never_sends_a_model_id_on_any_provider(
            self, provider, caplog):
        """The cross-namespace leak must be structurally impossible.

        With an empty model there is no id to send, so no provider may even
        construct a backbone — for Azure that is the difference between a
        heuristic summary and ``.../deployments//chat/completions``.
        """
        constructed = []

        class FakeBackbone:
            def __init__(self, cfg):
                constructed.append(cfg)

            def generate(self, *a, **k):
                raise AssertionError(f"model id sent to {provider}")

        with patch("superlocalmemory.llm.backbone.LLMBackbone", FakeBackbone), \
                patch.object(Summarizer, "_call_llm") as call_llm, \
                caplog.at_level(logging.WARNING, logger=_SUMMARY_LOGGER):
            out = Summarizer(SimpleNamespace(
                mode="c",
                llm=LLMConfig(provider=provider, model="", api_key="k",
                              api_base="https://example.invalid"))).summarize_cluster(
                [{"content": "Alpha happened. Beta followed."}])
        assert constructed == []
        assert not call_llm.called
        assert "Alpha happened." in out
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert provider in warnings[0].getMessage()
        assert "no model is configured" in warnings[0].getMessage()

    def test_azure_empty_model_attempts_no_request_at_all(self, monkeypatch):
        """Wire-level: Azure's model lives in the URL path, not the payload.

        A dataclass-level assertion is blind to this — an empty deployment
        still builds a request URL, just a malformed one.
        """
        import superlocalmemory.llm.backbone as backbone_mod
        import httpx

        attempted = []

        def _boom(*a, **k):
            attempted.append((a, k))
            raise AssertionError("no request may be attempted without a model")

        monkeypatch.setattr(backbone_mod.LLMBackbone, "_build_azure", _boom)
        monkeypatch.setattr(backbone_mod.LLMBackbone, "_build_request", _boom)
        monkeypatch.setattr(httpx, "post", _boom)
        monkeypatch.setattr(httpx.Client, "post", _boom)

        out = Summarizer(SimpleNamespace(
            mode="c",
            llm=LLMConfig(provider="azure", model="", api_key="k",
                          api_base="https://contoso.openai.azure.com"),
        )).summarize_cluster([{"content": "Alpha happened. Beta followed."}])
        assert attempted == []
        assert "Alpha happened." in out
        assert "deployments//" not in out

    def test_empty_string_falls_back_to_heuristic(self):
        class FakeBackbone:
            def __init__(self, cfg):
                pass

            def generate(self, *a, **k):
                return ""  # content-filter refusal shape

        with patch("superlocalmemory.llm.backbone.LLMBackbone", FakeBackbone):
            out = Summarizer(_cfg()).summarize_cluster(
                [{"content": "First real sentence here. Second follows."}])
        assert out != ""
        assert "First real sentence here." in out

    def test_exception_falls_back_to_heuristic(self):
        with patch("superlocalmemory.llm.backbone.LLMBackbone",
                   side_effect=Exception("boom")):
            out = Summarizer(_cfg()).summarize_cluster(
                [{"content": "Alpha happened. Beta followed."}])
        assert "Alpha happened." in out

    def test_mode_a_never_touches_llm(self):
        with patch("superlocalmemory.llm.backbone.LLMBackbone",
                   side_effect=AssertionError("must not construct")):
            out = Summarizer(_cfg(mode="a", provider="")).summarize_cluster(
                [{"content": "Alpha happened. Beta followed."}])
        assert "Alpha happened." in out


class TestChatStreamEffort:
    def _run(self, provider, effort, cfg_effort=""):
        from superlocalmemory.server.routes import chat as chat_mod
        captured = {}

        class FakeResp:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                yield 'data: {"choices": [{"delta": {"content": "hi"}}]}'
                yield "data: [DONE]"

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, headers=None):
                captured["payload"] = json
                captured["url"] = url
                return FakeResp()

        async def go():
            with patch("httpx.AsyncClient", FakeClient):
                return [t async for t in chat_mod._stream_openai_compat(
                    [{"role": "user", "content": "q"}], "m", "k",
                    "", provider, reasoning_effort=effort)]
        tokens = asyncio.run(go())
        assert tokens == ["hi"]
        return captured.get("payload", {})

    def test_openrouter_carries_effort(self):
        payload = self._run("openrouter", "low")
        assert payload.get("reasoning") == {"effort": "low"}

    def test_unknown_effort_dropped(self):
        payload = self._run("openrouter", "turbo")
        assert "reasoning" not in payload

    def test_non_openrouter_untouched(self):
        for provider in ("openai", "azure", "anthropic"):
            payload = self._run(provider, "low")
            assert "reasoning" not in payload

    def test_resolver_precedence_shared_with_backbone(self):
        import os
        from superlocalmemory.llm.backbone import LLMBackbone
        os.environ.pop("SLM_REASONING_EFFORT", None)
        assert LLMBackbone._resolve_reasoning_effort(None, "low") == "low"
        assert LLMBackbone._resolve_reasoning_effort(None, "") == ""
        os.environ["SLM_REASONING_EFFORT"] = "medium"
        try:
            assert LLMBackbone._resolve_reasoning_effort(None, "low") == "medium"
            assert LLMBackbone._resolve_reasoning_effort("high", "low") == "high"
        finally:
            os.environ.pop("SLM_REASONING_EFFORT", None)
