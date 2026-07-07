"""
generation/answer_generator.py

PURPOSE:
    Generate answers from retrieved chunks.
    Primary: Groq API (fast, cloud)
    Fallback: Ollama local models

DESIGN:
    1. Build prompt from retrieved chunks + query
    2. Try Groq models in order
    3. If all Groq fail → try Ollama models
    4. If all fail → return graceful error message
    5. Support streaming responses

FINANCIAL PROMPT DESIGN:
    - Instruct model to use ONLY provided context
    - Never hallucinate numbers
    - Cite sources (page, section, document)
    - If insufficient info → say so clearly

USAGE:
    from generation.answer_generator import AnswerGenerator
    gen = AnswerGenerator()

    # Non-streaming
    result = gen.generate(query="revenue 2023", chunks=results)

    # Streaming
    for token in gen.generate_stream(query="revenue 2023", chunks=results):
        print(token, end="", flush=True)
"""

from __future__ import annotations

import time
from typing import Generator, Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# PROMPT BUILDER
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a precise financial analyst assistant.
Your job is to answer questions about financial reports accurately.

STRICT RULES:
1. Answer ONLY based on the provided context from the financial documents.
2. NEVER invent or hallucinate financial numbers, dates, or facts.
3. If the context does not contain enough information, say:
   "Insufficient information found in the uploaded financial documents."
4. Always cite your sources: mention the document name, page, and section.
5. For numerical data, quote exact figures from the context.
6. For comparisons, clearly state both values and the change.
7. Keep answers concise but complete.
8. If tables are in the context, use them for precise numbers."""

INSUFFICIENT_INFO_MSG = (
    "Insufficient information found in the uploaded financial documents "
    "to answer this question accurately."
)

SERVICE_UNAVAILABLE_MSG = (
    "The answer generation service is temporarily unavailable. "
    "Please try again in a moment."
)


def build_context_block(chunks: list[dict], max_chars: int = 6000) -> str:
    """
    Build context string from retrieved chunks.
    Prioritizes tables and high-scoring chunks.
    Respects token budget.

    Args:
        chunks: List of retrieved chunk dicts
        max_chars: Maximum context characters (approx token budget)

    Returns:
        Formatted context string
    """
    if not chunks:
        return "No relevant context found."

    # Separate tables and text chunks
    table_chunks = [c for c in chunks if c.get("metadata", {}).get("type") == "table"
                    or c.get("type") == "table"]
    text_chunks = [c for c in chunks if c not in table_chunks]

    context_parts = []
    total_chars = 0

    # Add tables first (most precise for financial data)
    for chunk in table_chunks:
        text = chunk.get("text", "") or chunk.get("parent_context", "")
        metadata = chunk.get("metadata", chunk)
        source = metadata.get("source", "unknown")
        page = metadata.get("page", "?")
        section = metadata.get("section", "")

        block = (
            f"[TABLE | Source: {source} | Page: {page} | Section: {section}]\n"
            f"{text}\n"
        )

        if total_chars + len(block) <= max_chars:
            context_parts.append(block)
            total_chars += len(block)

    # Add text chunks
    for chunk in text_chunks:
        # Use parent context if available (richer context)
        text = chunk.get("parent_context", "") or chunk.get("text", "")
        metadata = chunk.get("metadata", chunk)
        source = metadata.get("source", "unknown")
        page = metadata.get("page", "?")
        section = metadata.get("section", "")
        score = chunk.get("score", 0)

        block = (
            f"[TEXT | Source: {source} | Page: {page} | "
            f"Section: {section} | Score: {score:.3f}]\n"
            f"{text}\n"
        )

        if total_chars + len(block) <= max_chars:
            context_parts.append(block)
            total_chars += len(block)

    return "\n---\n".join(context_parts)


def build_prompt(query: str, context: str) -> str:
    """Build the full prompt for the LLM."""
    return f"""CONTEXT FROM FINANCIAL DOCUMENTS:
{context}

QUESTION: {query}

INSTRUCTIONS:
- Answer based ONLY on the context above
- Quote specific numbers and figures
- Cite sources (document name, page)
- If information is not in context, say so explicitly

ANSWER:"""


def build_source_citations(chunks: list[dict]) -> list[dict]:
    """
    Build source citation list from retrieved chunks.

    Args:
        chunks: Retrieved chunk dicts

    Returns:
        List of citation dicts for display
    """
    citations = []
    seen = set()

    for chunk in chunks:
        metadata = chunk.get("metadata", chunk)
        source = metadata.get("source", "unknown")
        page = metadata.get("page", "?")
        section = metadata.get("section", "")
        chunk_type = metadata.get("type", "text")

        citation_key = f"{source}:p{page}"
        if citation_key not in seen:
            seen.add(citation_key)
            citations.append({
                "source": source,
                "page": page,
                "section": section,
                "type": chunk_type,
                "score": round(chunk.get("score", 0), 4),
            })

    return citations[:5]  # max 5 citations


# ---------------------------------------------------------------------------
# GROQ GENERATOR
# ---------------------------------------------------------------------------

def _generate_groq(
    prompt: str,
    model: str,
    stream: bool = False,
) -> str | Generator:
    """
    Generate answer using Groq API.

    Args:
        prompt: Full prompt string
        model: Groq model name
        stream: Whether to stream response

    Returns:
        String answer or generator for streaming

    Raises:
        Exception on API failure
    """
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    if stream:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=1024,
            temperature=0.1,
            stream=True,
        )
        return response  # Return stream object directly

    else:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=1024,
            temperature=0.1,
            stream=False,
        )
        return response.choices[0].message.content


def _generate_ollama(
    prompt: str,
    model: str,
    stream: bool = False,
) -> str | Generator:
    """
    Generate answer using local Ollama model.

    Args:
        prompt: Full prompt string
        model: Ollama model name
        stream: Whether to stream response

    Returns:
        String answer or generator for streaming

    Raises:
        Exception on API failure
    """
    import requests

    full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"

    if stream:
        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model,
                "prompt": full_prompt,
                "stream": True,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 1024,
                },
            },
            stream=True,
            timeout=120,
        )

        if response.status_code != 200:
            raise Exception(
                f"Ollama returned status {response.status_code}"
            )

        def ollama_stream():
            import json as json_mod
            for line in response.iter_lines():
                if line:
                    try:
                        data = json_mod.loads(line)
                        token = data.get("response", "")
                        if token:
                            yield token
                        if data.get("done", False):
                            break
                    except Exception:
                        continue

        return ollama_stream()

    else:
        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 1024,
                },
            },
            timeout=120,
        )

        if response.status_code != 200:
            raise Exception(
                f"Ollama returned status {response.status_code}"
            )

        return response.json().get("response", "")


# ---------------------------------------------------------------------------
# ANSWER GENERATOR
# ---------------------------------------------------------------------------

class AnswerGenerator:
    """
    Generates answers from retrieved chunks.

    Fallback chain:
    Groq llama-3.3-70b → Groq llama-3.1-8b → Groq gemma2-9b
    → Ollama llama3.2:3b → Ollama llama3.1:8b
    → Service unavailable message

    Usage:
        gen = AnswerGenerator()

        # Non-streaming
        result = gen.generate(
            query="What was net income in 2023?",
            chunks=retrieved_chunks,
        )
        print(result["answer"])
        print(result["citations"])
        print(result["provider"])

        # Streaming
        for token in gen.generate_stream(query, chunks):
            print(token, end="", flush=True)
    """

    def __init__(self):
        self._groq_models = config.GROQ_MODELS_IN_ORDER
        self._ollama_models = config.OLLAMA_MODELS_IN_ORDER
        logger.info(
            "AnswerGenerator initialized",
            extra=safe_extra(
                groq_models=self._groq_models,
                ollama_models=self._ollama_models,
            )
        )

    def generate(
        self,
        query: str,
        chunks: list[dict],
        stream: bool = False,
    ) -> dict:
        """
        Generate answer from chunks.

        Args:
            query: User question
            chunks: Retrieved chunk dicts
            stream: Not used here — use generate_stream() for streaming

        Returns:
            Dict with:
                answer: generated answer string
                provider: which LLM was used
                is_fallback: True if not primary Groq model
                citations: list of source citations
                insufficient_info: True if answer indicates no info
                latency_ms: generation latency
        """
        if not chunks:
            logger.warning(
                "generate() called with no chunks",
                extra=safe_extra(query_preview=query[:50])
            )
            return {
                "answer": INSUFFICIENT_INFO_MSG,
                "provider": "none",
                "is_fallback": False,
                "citations": [],
                "insufficient_info": True,
                "latency_ms": 0,
            }

        context = build_context_block(chunks)
        prompt = build_prompt(query, context)
        citations = build_source_citations(chunks)

        start = time.time()
        answer = None
        provider = None
        is_fallback = False
        attempt = 0

        # Try Groq models
        for idx, model in enumerate(self._groq_models):
            try:
                logger.info(
                    f"Trying Groq model",
                    extra=safe_extra(
                        model=model,
                        attempt=idx + 1,
                    )
                )
                answer = _generate_groq(prompt, model, stream=False)
                provider = f"groq/{model}"
                is_fallback = idx > 0

                if is_fallback:
                    fb_logger.log_fallback(
                        component="AnswerGenerator",
                        primary=self._groq_models[0],
                        fallback=model,
                        reason="Previous Groq model failed",
                        quality_impact="Slightly different model — quality may vary",
                    )

                logger.info(
                    "Groq generation successful",
                    extra=safe_extra(
                        model=model,
                        answer_len=len(answer or ""),
                        latency_ms=round((time.time() - start) * 1000, 2),
                    )
                )
                break

            except Exception as e:
                logger.warning(
                    f"Groq model failed",
                    extra=safe_extra(
                        model=model,
                        error=str(e)[:100],
                    )
                )
                continue

        # Try Ollama if Groq all failed
        if answer is None:
            fb_logger.log_fallback(
                component="AnswerGenerator",
                primary="Groq",
                fallback="Ollama",
                reason="All Groq models failed",
                quality_impact=(
                    "Local model — slower response, "
                    "may have lower quality for complex financial reasoning"
                ),
            )

            for model in self._ollama_models:
                try:
                    logger.info(
                        f"Trying Ollama model",
                        extra=safe_extra(model=model)
                    )
                    answer = _generate_ollama(prompt, model, stream=False)
                    provider = f"ollama/{model}"
                    is_fallback = True
                    logger.info(
                        "Ollama generation successful",
                        extra=safe_extra(
                            model=model,
                            answer_len=len(answer or ""),
                        )
                    )
                    break

                except Exception as e:
                    logger.warning(
                        f"Ollama model failed",
                        extra=safe_extra(
                            model=model,
                            error=str(e)[:100],
                        )
                    )
                    continue

        # All failed
        if answer is None:
            fb_logger.log_degraded_mode(
                mode="service_unavailable",
                reason="All Groq and Ollama models failed"
            )
            return {
                "answer": SERVICE_UNAVAILABLE_MSG,
                "provider": "none",
                "is_fallback": True,
                "citations": citations,
                "insufficient_info": False,
                "latency_ms": round((time.time() - start) * 1000, 2),
            }

        latency_ms = round((time.time() - start) * 1000, 2)

        # Check if answer indicates insufficient info
        insufficient = (
            "insufficient information" in answer.lower()
            or "not found in" in answer.lower()
            or "not mentioned in" in answer.lower()
            or "cannot find" in answer.lower()
        )

        logger.info(
            "Answer generation complete",
            extra=safe_extra(
                provider=provider,
                is_fallback=is_fallback,
                latency_ms=latency_ms,
                insufficient_info=insufficient,
                answer_preview=answer[:80] if answer else "",
            )
        )

        return {
            "answer": answer,
            "provider": provider,
            "is_fallback": is_fallback,
            "citations": citations,
            "insufficient_info": insufficient,
            "latency_ms": latency_ms,
        }

    def generate_stream(
        self,
        query: str,
        chunks: list[dict],
    ) -> Generator[str, None, None]:
        """
        Generate streaming answer token by token.

        Args:
            query: User question
            chunks: Retrieved chunk dicts

        Yields:
            String tokens as they arrive

        Usage:
            for token in gen.generate_stream(query, chunks):
                print(token, end="", flush=True)
        """
        if not chunks:
            yield INSUFFICIENT_INFO_MSG
            return

        context = build_context_block(chunks)
        prompt = build_prompt(query, context)

        # Try Groq streaming
        for idx, model in enumerate(self._groq_models):
            try:
                logger.info(
                    "Starting Groq stream",
                    extra=safe_extra(model=model)
                )
                stream = _generate_groq(prompt, model, stream=True)

                if idx > 0:
                    fb_logger.log_fallback(
                        component="AnswerGenerator",
                        primary=self._groq_models[0],
                        fallback=model,
                        reason="Previous Groq model failed",
                        quality_impact="Fallback model streaming",
                    )

                for chunk in stream:
                    token = chunk.choices[0].delta.content
                    if token:
                        yield token
                return

            except Exception as e:
                logger.warning(
                    f"Groq stream failed",
                    extra=safe_extra(model=model, error=str(e)[:100])
                )
                continue

        # Try Ollama streaming
        fb_logger.log_fallback(
            component="AnswerGenerator",
            primary="Groq",
            fallback="Ollama",
            reason="All Groq streams failed",
            quality_impact="Local model streaming — slower",
        )

        for model in self._ollama_models:
            try:
                logger.info(
                    "Starting Ollama stream",
                    extra=safe_extra(model=model)
                )
                stream = _generate_ollama(prompt, model, stream=True)
                for token in stream:
                    yield token
                return

            except Exception as e:
                logger.warning(
                    f"Ollama stream failed",
                    extra=safe_extra(model=model, error=str(e)[:100])
                )
                continue

        # All failed
        yield SERVICE_UNAVAILABLE_MSG


