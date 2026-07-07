"""
retrieval/reranker.py

PURPOSE:
    Rerank retrieved chunks using cross-encoder models.
    Improves retrieval precision after RRF fusion.

POSITION IN PIPELINE:
    Hybrid Retrieval (BM25 + Vector + RRF)
    → Reranker (cross-encoder scores top 20)
    → top_k results sent to generator

WHY RERANKING MATTERS:
    RRF fusion gives good recall but imperfect precision.
    Cross-encoder reads (query, chunk) pair together →
    much better relevance scoring than bi-encoder similarity.

    Example:
        Query: "net income 2023"
        RRF rank 1: chunk about "income tax 2023" (keyword match)
        RRF rank 3: chunk about "net income was $724M" (actual answer)
        Reranker correctly promotes rank 3 to rank 1.

FALLBACK CHAIN:
    Primary  : BAAI/bge-reranker-base
    Fallback : cross-encoder/ms-marco-MiniLM-L-6-v2
    Fallback : skip reranking, return RRF scores as-is

LATENCY NOTE:
    Rerank pool capped at top 20 candidates.
    BGE reranker on CPU: ~200-400ms for 20 candidates.
    This is acceptable for financial Q&A use case.

USAGE:
    from retrieval.reranker import Reranker
    reranker = Reranker()
    reranked = reranker.rerank(query="net income 2023", chunks=rrf_results)
"""

from __future__ import annotations

from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.fallback_manager import FallbackChain
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# RERANKER MODEL LOADERS
# ---------------------------------------------------------------------------

def _load_bge_reranker():
    """Load BAAI/bge-reranker-base cross-encoder model."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(
        config.RERANKER_PRIMARY,
        max_length=512,
    )
    logger.info(
        "BGE reranker loaded",
        extra=safe_extra(model=config.RERANKER_PRIMARY)
    )
    return model


def _load_msmarco_reranker():
    """Load cross-encoder/ms-marco-MiniLM-L-6-v2 fallback."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(
        config.RERANKER_FALLBACK,
        max_length=512,
    )
    logger.info(
        "MS-MARCO reranker loaded",
        extra=safe_extra(model=config.RERANKER_FALLBACK)
    )
    return model


# ---------------------------------------------------------------------------
# RERANKER CLASS
# ---------------------------------------------------------------------------

class Reranker:
    """
    Cross-encoder reranker for retrieved chunks.

    Fallback chain:
    1. BAAI/bge-reranker-base (primary)
    2. cross-encoder/ms-marco-MiniLM-L-6-v2 (fallback)
    3. Skip reranking — return RRF scores as-is (degraded)

    Usage:
        reranker = Reranker()
        reranked = reranker.rerank(
            query="What was net income in 2023?",
            chunks=rrf_results,
            top_k=5
        )
    """

    def __init__(self):
        self._model = None
        self._model_name: Optional[str] = None
        self._is_fallback: bool = False
        self._reranking_available: bool = True
        logger.info("Reranker initialized (model not loaded yet — lazy load)")

    def _load_model(self) -> bool:
        """
        Lazy-load reranker model with fallback chain.
        Only loads when first rerank() call is made.

        Returns:
            True if model loaded successfully
        """
        if self._model is not None:
            return True

        chain = FallbackChain(
            name="RerankerModel",
            raise_on_exhausted=False
        )

        result = chain.execute(
            providers=[
                (config.RERANKER_PRIMARY,  _load_bge_reranker),
                (config.RERANKER_FALLBACK, _load_msmarco_reranker),
            ],
            quality_impact_on_fallback=(
                "Fallback reranker active — "
                "reranking quality slightly lower but still effective"
            )
        )

        if result is None:
            fb_logger.log_fallback(
                component="Reranker",
                primary=config.RERANKER_PRIMARY,
                fallback="no_reranking",
                reason="All reranker models failed to load",
                quality_impact=(
                    "Reranking skipped — using RRF scores only. "
                    "Retrieval precision may be lower for complex queries."
                ),
            )
            self._reranking_available = False
            return False

        self._model = result.value
        self._model_name = result.provider
        self._is_fallback = result.is_fallback

        logger.info(
            "Reranker model ready",
            extra=safe_extra(
                model=self._model_name,
                is_fallback=self._is_fallback,
            )
        )
        return True

    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_k: int = config.RERANK_TOP_K,
        max_candidates: int = 20,
    ) -> list[dict]:
        """
        Rerank chunks using cross-encoder model.

        Args:
            query: User query string
            chunks: Retrieved chunks from RRF fusion (sorted by RRF score)
            top_k: Number of top results to return after reranking
            max_candidates: Max chunks to pass to reranker
                            (cap for latency control)

        Returns:
            Reranked list of chunk dicts with rerank_score added
            If reranking unavailable → returns original list trimmed to top_k

        Latency note:
            Cap max_candidates at 20 to keep reranking under 500ms on CPU
        """
        if not chunks:
            return []

        # Lazy load model
        model_ready = self._load_model()

        if not model_ready or not self._reranking_available:
            logger.warning(
                "Reranking skipped — returning RRF results",
                extra=safe_extra(
                    reason="model_unavailable",
                    returning=min(top_k, len(chunks)),
                )
            )
            # Tag chunks with rerank mode
            for chunk in chunks:
                chunk["rerank_score"]  = chunk.get("score", 0)
                chunk["rerank_mode"]   = "skipped_rrf_only"
            return chunks[:top_k]

        # Limit candidates for latency
        candidates = chunks[:max_candidates]

        logger.info(
            "Starting reranking",
            extra=safe_extra(
                query_preview=query[:60],
                candidates=len(candidates),
                top_k=top_k,
                model=self._model_name,
            )
        )

        with log_latency(logger, f"rerank:n={len(candidates)}"):
            try:
                # Build (query, passage) pairs for cross-encoder
                pairs = [
                    (query, chunk.get("text", ""))
                    for chunk in candidates
                ]

                # Score all pairs
                scores = self._model.predict(
                    pairs,
                    show_progress_bar=False,
                )

                # Attach rerank scores to chunks
                scored_chunks = []
                for chunk, score in zip(candidates, scores):
                    chunk_copy = dict(chunk)
                    chunk_copy["rerank_score"]     = float(score)
                    chunk_copy["original_rrf_score"] = chunk.get("score", 0)
                    chunk_copy["score"]            = float(score)
                    chunk_copy["rerank_mode"]      = self._model_name
                    scored_chunks.append(chunk_copy)

                # Sort by rerank score descending
                scored_chunks.sort(
                    key=lambda x: x["rerank_score"],
                    reverse=True
                )

                final = scored_chunks[:top_k]

                logger.info(
                    "Reranking complete",
                    extra=safe_extra(
                        model=self._model_name,
                        candidates=len(candidates),
                        returned=len(final),
                        top_rerank_score=round(final[0]["rerank_score"], 4)
                        if final else 0,
                    )
                )

                return final

            except Exception as e:
                fb_logger.log_fallback(
                    component="Reranker",
                    primary=self._model_name or "unknown",
                    fallback="rrf_scores",
                    reason=str(e),
                    quality_impact=(
                        "Reranking failed mid-run — "
                        "falling back to RRF scores for ranking"
                    ),
                )
                # Return original RRF-sorted results
                for chunk in chunks:
                    chunk["rerank_score"] = chunk.get("score", 0)
                    chunk["rerank_mode"]  = "fallback_rrf"
                return chunks[:top_k]

    @property
    def model_name(self) -> Optional[str]:
        """Active reranker model name."""
        return self._model_name

    @property
    def is_available(self) -> bool:
        """True if reranking is available."""
        return self._reranking_available

    @property
    def is_fallback(self) -> bool:
        """True if fallback reranker is active."""
        return self._is_fallback

    def get_stats(self) -> dict:
        """Return reranker status."""
        return {
            "model":              self._model_name,
            "is_fallback":        self._is_fallback,
            "reranking_available": self._reranking_available,
            "primary_model":      config.RERANKER_PRIMARY,
            "fallback_model":     config.RERANKER_FALLBACK,
        }
    
