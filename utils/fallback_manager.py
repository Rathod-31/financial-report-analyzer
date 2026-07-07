"""
utils/fallback_manager.py

PURPOSE:
    Provider-agnostic fallback chain executor.
    Every major component uses this to try primary → fallback1 → fallback2
    without duplicating try/except logic everywhere.

DESIGN:
    - FallbackChain: tries callables in order, returns first success
    - ProviderResult: structured result with metadata about which provider worked
    - Each failure is logged clearly — no silent failures
    - If ALL providers fail → raises FallbackExhaustedError with full trace

USAGE:
    from utils.fallback_manager import FallbackChain, ProviderResult

    chain = FallbackChain(name="VectorStore")
    result = chain.execute([
        ("Qdrant",   lambda: qdrant_search(query)),
        ("ChromaDB", lambda: chroma_search(query)),
        ("FAISS",    lambda: faiss_search(query)),
    ])
    print(result.value)       # actual result
    print(result.provider)    # which one worked
    print(result.is_fallback) # True if not primary
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# CUSTOM EXCEPTIONS
# ---------------------------------------------------------------------------

class FallbackExhaustedError(Exception):
    """
    Raised when ALL providers in a fallback chain have failed.
    Contains full failure trace for debugging.
    """

    def __init__(self, chain_name: str, failures: list[dict]):
        self.chain_name = chain_name
        self.failures = failures
        failure_summary = " | ".join(
            f"{f['provider']}: {f['error']}" for f in failures
        )
        super().__init__(
            f"All providers exhausted in '{chain_name}': {failure_summary}"
        )


class ProviderUnavailableError(Exception):
    """
    Raised when a specific provider is explicitly unavailable
    (e.g., model not installed, API key missing).
    Different from a runtime error — this is a config/setup issue.
    """
    pass


# ---------------------------------------------------------------------------
# PROVIDER RESULT
# ---------------------------------------------------------------------------

@dataclass
class ProviderResult:
    """
    Structured result from a fallback chain execution.

    Attributes:
        value:          The actual return value from the successful provider
        provider:       Name of provider that succeeded (e.g., 'Qdrant')
        is_fallback:    True if primary provider failed
        fallback_level: 0 = primary, 1 = first fallback, 2 = second, etc.
        latency_ms:     Time taken by successful provider
        failures:       List of providers that failed before this one
        chain_name:     Name of the chain (for logging/debugging)
    """
    value: Any
    provider: str
    is_fallback: bool
    fallback_level: int
    latency_ms: float
    failures: list[dict] = field(default_factory=list)
    chain_name: str = ""

    @property
    def had_failures(self) -> bool:
        """True if any provider failed before success."""
        return len(self.failures) > 0

    def __repr__(self) -> str:
        fallback_str = f" [FALLBACK level={self.fallback_level}]" \
            if self.is_fallback else " [PRIMARY]"
        return (
            f"ProviderResult(provider={self.provider}{fallback_str}, "
            f"latency={self.latency_ms:.1f}ms, "
            f"failures={len(self.failures)})"
        )


# ---------------------------------------------------------------------------
# FALLBACK CHAIN EXECUTOR
# ---------------------------------------------------------------------------

class FallbackChain:
    """
    Executes a list of provider callables in order.
    Returns first success as ProviderResult.
    Raises FallbackExhaustedError if all fail.

    Usage:
        chain = FallbackChain(name="EmbeddingModel")
        result = chain.execute([
            ("BGE",    lambda: load_bge_model()),
            ("MiniLM", lambda: load_minilm_model()),
        ])
        model = result.value

    Args:
        name: Human-readable name for this chain (used in logs)
        raise_on_exhausted: If True, raise FallbackExhaustedError when all fail
                            If False, return None result (caller handles)
    """

    def __init__(
        self,
        name: str,
        raise_on_exhausted: bool = True
    ):
        self.name = name
        self.raise_on_exhausted = raise_on_exhausted

    def execute(
        self,
        providers: list[tuple[str, Callable]],
        quality_impact_on_fallback: str = "unknown"
    ) -> Optional[ProviderResult]:
        """
        Try each provider in order. Return first success.

        Args:
            providers: List of (name, callable) tuples in priority order
            quality_impact_on_fallback: Describe quality change on fallback

        Returns:
            ProviderResult on success
            None if raise_on_exhausted=False and all fail

        Raises:
            FallbackExhaustedError if raise_on_exhausted=True and all fail
        """
        failures = []

        for idx, (provider_name, provider_fn) in enumerate(providers):
            start = time.time()
            try:
                logger.info(
                    f"Trying provider: {provider_name}",
                    extra=safe_extra(
                        chain=self.name,
                        provider=provider_name,
                        attempt=idx + 1,
                        total=len(providers),
                    )
                )

                value = provider_fn()
                latency_ms = (time.time() - start) * 1000
                is_fallback = idx > 0

                # Log fallback usage clearly
                if is_fallback and failures:
                    fb_logger.log_fallback(
                        component=self.name,
                        primary=providers[0][0],
                        fallback=provider_name,
                        reason=failures[-1]["error"],
                        quality_impact=quality_impact_on_fallback,
                    )

                logger.info(
                    f"Provider succeeded: {provider_name}",
                    extra=safe_extra(
                        chain=self.name,
                        provider=provider_name,
                        fallback_level=idx,
                        latency_ms=round(latency_ms, 2),
                    )
                )

                return ProviderResult(
                    value=value,
                    provider=provider_name,
                    is_fallback=is_fallback,
                    fallback_level=idx,
                    latency_ms=round(latency_ms, 2),
                    failures=failures,
                    chain_name=self.name,
                )

            except Exception as e:
                latency_ms = (time.time() - start) * 1000
                error_str = f"{type(e).__name__}: {str(e)}"

                failures.append({
                    "provider": provider_name,
                    "error": error_str,
                    "latency_ms": round(latency_ms, 2),
                })

                logger.warning(
                    f"Provider failed: {provider_name}",
                    extra=safe_extra(
                        chain=self.name,
                        provider=provider_name,
                        error=error_str,
                        will_try_next=idx < len(providers) - 1,
                    )
                )

        # All providers exhausted
        fb_logger.log_degraded_mode(
            mode=f"{self.name} — all providers failed",
            reason=" | ".join(f["error"] for f in failures)
        )

        if self.raise_on_exhausted:
            raise FallbackExhaustedError(
                chain_name=self.name,
                failures=failures
            )

        return None


# ---------------------------------------------------------------------------
# CONVENIENCE: SINGLE FUNCTION FALLBACK
# ---------------------------------------------------------------------------

def try_with_fallback(
    chain_name: str,
    providers: list[tuple[str, Callable]],
    default: Any = None,
    quality_impact: str = "unknown"
) -> tuple[Any, str]:
    """
    Simpler interface for one-off fallback chains.
    Returns (value, provider_name) tuple.
    Returns (default, "default") if all fail.

    Usage:
        value, provider = try_with_fallback(
            chain_name="TextSplitter",
            providers=[
                ("RecursiveChar", lambda: recursive_split(text)),
                ("CharSplitter",  lambda: char_split(text)),
                ("LineSplit",     lambda: line_split(text)),
            ],
            default=[],
            quality_impact="chunking quality may degrade"
        )

    Args:
        chain_name: Name for logging
        providers: List of (name, callable) in priority order
        default: Value to return if all providers fail
        quality_impact: Quality note for fallback logging

    Returns:
        Tuple of (result_value, provider_name_that_worked)
    """
    chain = FallbackChain(name=chain_name, raise_on_exhausted=False)
    result = chain.execute(
        providers=providers,
        quality_impact_on_fallback=quality_impact
    )

    if result is not None:
        return result.value, result.provider

    logger.error(
        f"All providers failed in '{chain_name}' — using default",
        extra=safe_extra(
            chain=chain_name,
            default_type=type(default).__name__,
        )
    )
    return default, "default"


# ---------------------------------------------------------------------------
# OLLAMA AVAILABILITY CHECKER
# ---------------------------------------------------------------------------

def check_ollama_models(
    base_url: str,
    required_models: list[str]
) -> dict[str, bool]:
    """
    Check which Ollama models are actually available.
    Prevents calling unavailable models in fallback chain.

    Args:
        base_url: Ollama server URL (e.g., http://localhost:11434)
        required_models: List of model names to check

    Returns:
        Dict mapping model_name → bool (True = available)

    Usage:
        availability = check_ollama_models(
            "http://localhost:11434",
            ["llama3.2:3b", "llama3.1:8b", "mistral"]
        )
    """
    try:
        import requests
        response = requests.get(
            f"{base_url}/api/tags",
            timeout=5
        )
        if response.status_code != 200:
            logger.warning(
                "Ollama not responding",
                extra=safe_extra(
                    url=base_url,
                    status_code=response.status_code
                )
            )
            return {m: False for m in required_models}

        data = response.json()
        available = {
            model["name"].split(":")[0]
            for model in data.get("models", [])
        }
        # Also check full names
        available_full = {
            model["name"]
            for model in data.get("models", [])
        }

        result = {}
        for model in required_models:
            model_base = model.split(":")[0]
            is_available = (
                model in available_full
                or model_base in available
            )
            result[model] = is_available
            logger.info(
                f"Ollama model check: {model}",
                extra=safe_extra(
                    model=model,
                    available=is_available
                )
            )

        return result

    except Exception as e:
        logger.warning(
            f"Cannot reach Ollama server: {e}",
            extra=safe_extra(url=base_url, error=str(e))
        )
        return {m: False for m in required_models}


# ---------------------------------------------------------------------------
# GROQ AVAILABILITY CHECKER
# ---------------------------------------------------------------------------

def check_groq_models(
    api_key: str,
    model_names: list[str]
) -> dict[str, bool]:
    """
    Check which Groq models are currently available.
    Groq deprecates models — always verify at runtime.

    Args:
        api_key: Groq API key
        model_names: List of model names to verify

    Returns:
        Dict mapping model_name → bool (True = available)
    """
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        models_response = client.models.list()
        available_ids = {m.id for m in models_response.data}

        result = {}
        for model in model_names:
            is_available = model in available_ids
            result[model] = is_available
            log_fn = logger.info if is_available else logger.warning
            log_fn(
                f"Groq model check: {model}",
                extra=safe_extra(
                    model=model,
                    available=is_available
                )
            )

        return result

    except Exception as e:
        logger.warning(
            f"Cannot verify Groq models: {e}",
            extra=safe_extra(error=str(e))
        )
        # Assume all available if we cannot check
        # Better to try and fail than skip valid models
        return {m: True for m in model_names}
    
