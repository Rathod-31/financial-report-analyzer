"""Compatibility API for the legacy local pipeline.

The deployment uses app.session_engine directly. This adapter shares its
bounded, evidence-validated provider and buffers complete responses before
publishing, so a partial failed model cannot contaminate a fallback answer.
"""
from __future__ import annotations

import time
from app.session_engine import (
    Passage, Citation, MODELS, make_provider, validate_generated,
    INSUFFICIENT, MAX_CONTEXT,
)
from config import config

INSUFFICIENT_INFO_MSG = INSUFFICIENT
SERVICE_UNAVAILABLE_MSG = (
    "Cloud AI is unavailable. Review the retrieved evidence or configure a supported provider."
)


def _selected(chunks, max_chars=6000):
    result = []
    budget = max_chars
    for c in sorted(chunks, key=lambda c: 0 if c.get("metadata", {}).get("type", c.get("type")) == "table" else 1):
        m = c.get("metadata", c)
        typ = m.get("type", c.get("type", "text"))
        content = (c.get("text") or c.get("parent_context") or "") if typ == "table" else (c.get("parent_context") or c.get("text") or "")
        if not content.strip():
            continue
        try:
            page = int(m.get("page", 0))
        except (ValueError, TypeError):
            page = 0
        p = Passage(str(m.get("source", "unknown")), page, content, typ, section=str(m.get("section", "")))
        block = _block(p)
        if len(block) + 5 <= budget:
            result.append((p, c))
            budget -= len(block) + 5
    return result


def _block(p):
    return f"[{p.kind.upper()} | Source: {p.source} | Page: {p.page} | Section: {p.section}]\n{p.text}\n"


def build_context_block(chunks: list[dict], max_chars: int = 6000) -> str:
    return "\n---\n".join(_block(p) for p, _ in _selected(chunks, max_chars))


def build_prompt(query: str, context: str) -> str:
    return f"Use only the provided evidence.\nCONTEXT:\n{context}\nQUESTION: {query}"


def build_source_citations(chunks: list[dict], max_chars: int = 6000) -> list[dict]:
    """Candidate sources included in the context (not verified answer citations)."""
    seen = set()
    citations = []
    for p, c in _selected(chunks, max_chars):
        if (p.source, p.page) in seen:
            continue
        seen.add((p.source, p.page))
        citations.append({"source": p.source, "page": p.page, "section": p.section, "type": p.kind,
                          "score": round(float(c.get("score", 0)), 4)})
    return citations


class AnswerGenerator:
    """Backward-compatible synchronous API; no incomplete streamed answers."""
    def __init__(self):
        self.provider = make_provider(config.GROQ_API_KEY, config.GROQ_MODELS_IN_ORDER or MODELS)

    def generate(self, query: str, chunks: list[dict], stream: bool = False) -> dict:
        start = time.monotonic()
        selected = _selected(chunks)
        passages = [p for p, _ in selected]
        answer = self.provider(query, passages) if self.provider and passages else None
        if answer is None:
            text = SERVICE_UNAVAILABLE_MSG if passages else INSUFFICIENT_INFO_MSG
            result = dict(answer=text, provider="none", is_fallback=True, citations=[], insufficient_info=not passages)
        else:
            cites = [{"source": c.source, "page": c.page, "section": "", "type": "evidence", "score": 0,
                      "excerpt": c.excerpt} for c in answer.citations]
            result = dict(answer=answer.text, provider="groq", is_fallback=False, citations=cites, insufficient_info=not cites)
        result["latency_ms"] = round((time.monotonic() - start)*1000, 2)
        return result

    def generate_stream(self, query: str, chunks: list[dict]):
        # Do not emit partial text before validation and fallback decisions.
        yield self.generate(query, chunks)["answer"]
