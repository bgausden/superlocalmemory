#!/usr/bin/env python3
# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Effort A/B harness: verdict agreement + round-2 lift proxy + truncation.

Replays gray-zone retrieval judgments at provider-default (high) vs low
effort against deepseek/deepseek-v4.1-flash via OpenRouter and reports:
  - verdict agreement (low vs default)
  - truncation rate per effort (finish=length / unparseable JSON)
  - mean reasoning tokens per effort + projected $/day at current volume
  - refine query overlap (Jaccard) as a narrowing proxy for round-2 lift

Uses the SLM Mode-C key (never printed). ~32 small calls, roughly $0.02.
Usage: python3 scripts/slm_effort_ab.py [--cases N]
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request

MODEL = "deepseek/deepseek-v4.1-flash"
MAX_TOKENS = 512  # matches the new sufficiency/refine headroom

SUFFICIENCY_SYSTEM = (
    "You evaluate whether retrieved context is sufficient to answer a query. "
    'Respond ONLY with JSON: {"is_sufficient": true/false, "missing_information": "..."}'
)
REWRITE_SYSTEM = (
    "You rewrite queries for a memory retrieval system. "
    "Respond ONLY with a JSON array of 1-3 rewritten queries: "
    '["query1", "query2"]'
)

# (query, [context facts]) — mixed difficulty, gray-zone heavy.
CASES: list[tuple[str, list[str]]] = [
    ("Who approved the Q3 prod deploy?",
     ["deploy checklist lives in runbooks under release-eng",
      "Q3 deploy was approved by the release captain on 2026-09-18",
      "Q3 rotation lists Dana as primary, Lee as backup",
      "Dana was on leave the week of 2026-09-14",
      "Lee signed three deploy approvals in September"]),
    ("When did Caroline join the LGBTQ support group?",
     ["Caroline mentioned the support group in March",
      "the group meets Thursdays at the community center",
      "Caroline volunteers there since spring"]),
    ("What is the rollback procedure for the payments service?",
     ["runbook section 4 covers rollback for all services",
      "payments deploys require two signatures",
      "staging rollback was tested in August"]),
    ("Who owns the data retention policy?",
     ["legal approved retention schedule v2 in January",
      "Dana drafted the policy after the audit",
      "the policy lives in the compliance repo"]),
    ("Which model serves the recommendations endpoint?",
     ["recommendations moved to v4.1-flash in September",
      "latency SLO is 200ms p99",
      "the endpoint autoscales on GPU queue depth"]),
    ("What did the team decide about batch vs sync inference?",
     ["batch is 50% cheaper with a 24h window",
      "sync traffic peaks at 14 req/min",
      "the decision is pending cost analysis"]),
    ("Where is the staging database hosted?",
     ["staging runs in the EU region",
      "prod moved to multi-region in July",
      "backups are retained 30 days"]),
    ("Who is on call this week?",
     ["the rota lives in PagerDuty",
      "Lee covered last week",
      "Dana prefers not to be paged during leave"]),
]


def _key() -> str:
    """The Mode-C key from the same config.json slm itself reads.

    Uses SLMConfig.load() with its default path, so the data-root rules
    (SLM_DATA_DIR and friends) apply exactly as they do for the daemon. Never
    prints the key; fails with a clear message if no key is configured.
    """
    from superlocalmemory.core.config import SLMConfig

    key = (SLMConfig.load().llm.api_key or "").strip()
    if not key:
        sys.exit("No llm.api_key in slm config; set it with slm before running the A/B.")
    return key


def _call(key: str, system: str, prompt: str, effort: str | None) -> dict:
    body: dict = {"model": MODEL,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": prompt}],
                   "max_tokens": MAX_TOKENS, "temperature": 0.0}
    if effort is not None:
        body["reasoning"] = {"effort": effort}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=90))
    u = r.get("usage", {})
    det = u.get("completion_tokens_details", {}) or {}
    ch = r["choices"][0]
    return {"text": ch["message"].get("content") or "",
            "finish": ch.get("finish_reason"),
            "reasoning": det.get("reasoning_tokens", 0),
            "completion": u.get("completion_tokens", 0)}


def _parse_verdict(text: str):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except (json.JSONDecodeError, ValueError):
        return None
    return d.get("is_sufficient") if isinstance(d, dict) else None


def main() -> int:
    n = int(sys.argv[sys.argv.index("--cases") + 1]) if "--cases" in sys.argv else len(CASES)
    cases = CASES[:n]
    key = _key()
    est = len(cases) * 2 * 2 * 400 / 1e6 * 1.20
    print(f"cases={len(cases)} calls={len(cases)*4} est_cost=${est:.3f}")
    agree = trunc = {"default": 0, "low": 0}
    tok = {"default": [], "low": []}
    jaccards = []
    for qi, ctx in cases:
        verdicts = {}
        for tag, effort in (("default", None), ("low", "low")):
            s = _call(key, SUFFICIENCY_SYSTEM,
                      f"Query: {qi}\n\nRetrieved context:\n"
                      + "\n".join(f"- {c}" for c in ctx)
                      + "\n\nIs this context sufficient to answer the query?",
                      effort)
            v = _parse_verdict(s["text"])
            verdicts[tag] = v
            tok[tag].append(s["reasoning"])
            if v is None or s["finish"] == "length":
                trunc[tag] += 1
            r = _call(key, REWRITE_SYSTEM,
                      f"Original query: {qi}\nInsufficient results.\n"
                      f"Current results: {[c[:80] for c in ctx[:3]]}\n"
                      "Generate 2-3 refined search queries to find missing information.",
                      effort)
            verdicts[tag + "_rq"] = r["text"]
            tok[tag].append(r["reasoning"])
            if r["finish"] == "length":
                trunc[tag] += 1
        if verdicts["default"] == verdicts["low"]:
            agree_count = 1
        else:
            agree_count = 0
        agree["n"] = agree.get("n", 0) + agree_count
        try:
            a = set(json.loads(re.search(r"\[.*\]", verdicts["default_rq"] or "", re.DOTALL).group()))
            b = set(json.loads(re.search(r"\[.*\]", verdicts["low_rq"] or "", re.DOTALL).group()))
            jaccards.append(len(a & b) / max(len(a | b), 1))
        except (AttributeError, json.JSONDecodeError, ValueError):
            pass
        print(f"- {qi[:50]!r:54} default={verdicts['default']} low={verdicts['low']}")
    m = len(cases)
    import statistics
    print(f"\nverdict agreement: {agree.get('n',0)}/{m}")
    print(f"truncation/unparseable: default={trunc['default']}/{2*m} low={trunc['low']}/{2*m}")
    for tag in ("default", "low"):
        print(f"mean reasoning tokens: {tag}={statistics.mean(tok[tag]):.0f}")
    if jaccards:
        print(f"refine query overlap (Jaccard): mean={statistics.mean(jaccards):.2f} n={len(jaccards)}")
    dflt, low = statistics.mean(tok["default"]), statistics.mean(tok["low"])
    saved_day = (dflt - low) * 5931 / 1e6 * 1.20
    print(f"projected reasoning saving at 5931 req/day: ${saved_day:.2f}/day")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
