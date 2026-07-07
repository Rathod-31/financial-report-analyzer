"""
retrieval/hybrid_retriever.py

PURPOSE:
    Hybrid retrieval combining BM25 + Vector search with RRF fusion.
    Best of both worlds:
    - BM25: exact keyword/number matching (revenue 4820, year 2023)
    - Vector: semantic matching (profit → income, growth → increase)
    - RRF: merges both ranked lists into one ranked list

DESIGN:
    1. Run BM25 search → get ranked list with scores
    2. Run Vector search → get ranked list with scores
    3. Apply Reciprocal Rank Fusion (RRF) to merge lists
    4. Deduplicate by chunk_id
    5. Apply score threshold
    6. Fetch parent chunks for top results (context enrichment)
    7. Return final ranked list

RRF FORMULA:
    rrf_score(d) = sum(1 / (k + rank(d)))
    k = 60 (standard constant)

FALLBACK:
    BM25 fails → vector only mode
    Vector fails → BM25 only mode
    Both fail → empty result + clear message

USAGE:
    from retrieval.hybrid_retriever import HybridRetriever
    retriever = HybridRetriever(vector_store, bm25_handler, parent_lookup)
    results = retriever.retrieve("what was revenue in 2023", top_k=5)
"""

from __future__ import annotations

from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# RRF FUSION
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = config.RRF_K,
    id_field: str = "chunk_id",
) -> list[dict]:
    """
    Reciprocal Rank Fusion — merges multiple ranked lists.

    Formula: rrf_score(doc) = sum over lists of 1/(k + rank)
    Higher score = better combined ranking.

    Args:
        ranked_lists: List of ranked result lists
                      Each list is sorted best-first
        k: RRF constant (default 60 — standard value)
        id_field: Field to use as document ID for deduplication

    Returns:
        Single merged + deduplicated list sorted by RRF score desc
    """
    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc.get(id_field, "")
            if not doc_id:
                continue

            rrf_score = 1.0 / (k + rank)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + rrf_score

            # Keep doc with highest original score if seen multiple times
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
            else:
                existing_score = doc_map[doc_id].get("score", 0)
                if doc.get("score", 0) > existing_score:
                    doc_map[doc_id] = doc

    # Sort by RRF score
    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

    fused = []
    for doc_id in sorted_ids:
        doc = dict(doc_map[doc_id])
        doc["rrf_score"] = round(rrf_scores[doc_id], 6)
        doc["original_score"] = doc.get("score", 0)
        doc["score"] = doc["rrf_score"]
        fused.append(doc)

    return fused


def deduplicate_results(results: list[dict], id_field: str = "chunk_id") -> list[dict]:
    """
    Remove duplicate chunks by chunk_id.
    Keeps first occurrence (highest ranked).

    Args:
        results: List of result dicts
        id_field: Field to deduplicate on

    Returns:
        Deduplicated list preserving order
    """
    seen = set()
    unique = []
    for result in results:
        doc_id = result.get(id_field, "")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            unique.append(result)
    return unique


# ---------------------------------------------------------------------------
# HYBRID RETRIEVER
# ---------------------------------------------------------------------------

class HybridRetriever:
    """
    Hybrid retrieval: BM25 + Vector + RRF fusion.

    Supports:
    - Full hybrid (BM25 + Vector)
    - Vector-only fallback (if BM25 unavailable)
    - BM25-only fallback (if vector store unavailable)
    - Parent chunk fetching for context enrichment

    Usage:
        retriever = HybridRetriever(
            vector_store=vsm,
            bm25_handler=bm25,
            parent_lookup=chunker.build_parent_lookup(parents)
        )
        results = retriever.retrieve("revenue 2023", top_k=5)
    """

    def __init__(
    self,
    vector_store=None,
    bm25_handler=None,
    parent_lookup: Optional[dict] = None,
    reranker=None,
    rrf_k: int = config.RRF_K,
    ):
        self._vector_store = vector_store
        self._bm25 = bm25_handler
        self._parent_lookup = parent_lookup or {}
        self._rrf_k = rrf_k

        # Track which retrieval modes are available
        self._vector_available = vector_store is not None
        self._bm25_available = (
            bm25_handler is not None and bm25_handler.is_ready
        )
        self._reranker = reranker

        logger.info(
            "HybridRetriever initialized",
            extra=safe_extra(
                vector_available=self._vector_available,
                bm25_available=self._bm25_available,
                parent_lookup_size=len(self._parent_lookup),
                rrf_k=rrf_k,
            )
        )

    def retrieve(
        self,
        query: str,
        top_k: int = config.RERANK_TOP_K,
        filters: Optional[dict] = None,
        fetch_parents: bool = True,
    ) -> dict:
        """
        Main retrieval method.
        Runs hybrid search and returns ranked results with metadata.

        Args:
            query: User query string
            top_k: Final number of results to return
            filters: Optional metadata filters (company, year, type)
            fetch_parents: Whether to fetch parent context for results

        Returns:
            Dict with:
                results: list of ranked chunk dicts
                mode: retrieval mode used (hybrid/vector_only/bm25_only)
                bm25_count: number of BM25 results before fusion
                vector_count: number of vector results before fusion
                total_before_fusion: total candidates before RRF
                query: original query
        """
        if not query or not query.strip():
            return self._empty_result(query, "empty_query")

        logger.info(
            "Starting hybrid retrieval",
            extra=safe_extra(
                query_preview=query[:80],
                top_k=top_k,
                filters=str(filters),
            )
        )

        bm25_results = []
        vector_results = []
        mode = "hybrid"

        with log_latency(logger, f"hybrid_retrieve"):

            # -----------------------------------------------------------
            # BM25 RETRIEVAL
            # -----------------------------------------------------------
            if self._bm25_available:
                try:
                    bm25_results = self._bm25.search(
                        query=query,
                        top_k=config.BM25_TOP_K,
                        filters=filters,
                    )
                    logger.info(
                        "BM25 retrieval complete",
                        extra=safe_extra(
                            results=len(bm25_results),
                            query_preview=query[:50],
                        )
                    )
                except Exception as e:
                    fb_logger.log_fallback(
                        component="HybridRetriever",
                        primary="BM25",
                        fallback="vector_only",
                        reason=str(e),
                        quality_impact=(
                            "Exact keyword matching unavailable — "
                            "numeric queries may be less precise"
                        ),
                    )
                    self._bm25_available = False
            else:
                logger.warning("BM25 not available — skipping BM25 retrieval")

            # -----------------------------------------------------------
            # VECTOR RETRIEVAL
            # -----------------------------------------------------------
            if self._vector_available:
                try:
                    vector_results = self._vector_store.search(
                        query=query,
                        top_k=config.RETRIEVAL_TOP_K,
                        filters=filters,
                        score_threshold=config.SIMILARITY_THRESHOLD,
                    )
                    logger.info(
                        "Vector retrieval complete",
                        extra=safe_extra(
                            results=len(vector_results),
                            query_preview=query[:50],
                        )
                    )
                except Exception as e:
                    fb_logger.log_fallback(
                        component="HybridRetriever",
                        primary="VectorSearch",
                        fallback="bm25_only",
                        reason=str(e),
                        quality_impact=(
                            "Semantic search unavailable — "
                            "using keyword-only retrieval"
                        ),
                    )
                    self._vector_available = False
            else:
                logger.warning(
                    "Vector store not available — skipping vector retrieval"
                )

            # -----------------------------------------------------------
            # DETERMINE MODE + HANDLE NO RESULTS
            # -----------------------------------------------------------
            if not bm25_results and not vector_results:
                fb_logger.log_degraded_mode(
                    mode="no_retrieval",
                    reason="Both BM25 and vector search returned no results"
                )
                return self._empty_result(query, "no_results")

            if not bm25_results:
                mode = "vector_only"
            elif not vector_results:
                mode = "bm25_only"
            else:
                mode = "hybrid"

            # -----------------------------------------------------------
            # RRF FUSION
            # -----------------------------------------------------------
            if mode == "hybrid":
                fused = reciprocal_rank_fusion(
                    ranked_lists=[vector_results, bm25_results],
                    k=self._rrf_k,
                )
            elif mode == "vector_only":
                fused = vector_results
            else:
                fused = bm25_results

            # Deduplicate
            fused = deduplicate_results(fused)

            logger.info(
                "RRF fusion complete",
                extra=safe_extra(
                    mode=mode,
                    bm25_count=len(bm25_results),
                    vector_count=len(vector_results),
                    fused_count=len(fused),
                )
            )

            # -----------------------------------------------------------
            # FETCH PARENT CHUNKS FOR CONTEXT
            # -----------------------------------------------------------
            if fetch_parents and self._parent_lookup:
                fused = self._enrich_with_parents(fused)

            # -----------------------------------------------------------
            # TRIM TO TOP_K
            # -----------------------------------------------------------
            # -----------------------------------------------------------
            # RERANK (if reranker available)
            # -----------------------------------------------------------
            if self._reranker is not None:
                fused = self._reranker.rerank(
                    query=query,
                    chunks=fused,
                    top_k=top_k,
                    max_candidates=10,
                )
                final_results = fused
            else:
                final_results = fused[:top_k]            

        logger.info(
            "Hybrid retrieval complete",
            extra=safe_extra(
                mode=mode,
                final_count=len(final_results),
                top_score=round(final_results[0]["score"], 4)
                if final_results else 0,
            )
        )

        return {
            "results": final_results,
            "mode": mode,
            "bm25_count": len(bm25_results),
            "vector_count": len(vector_results),
            "total_before_fusion": len(bm25_results) + len(vector_results),
            "query": query,
            "filters": filters,
        }

    def _enrich_with_parents(self, results: list[dict]) -> list[dict]:
        """
        For each result, fetch its parent chunk and add as context.
        Parent provides broader context for answer generation.

        Args:
            results: List of result dicts (child chunks)

        Returns:
            Same list with parent_context added to each result
        """
        enriched = []
        for result in results:
            metadata = result.get("metadata", {})
            parent_id = metadata.get("parent_id", "")

            parent_context = ""
            if parent_id and parent_id in self._parent_lookup:
                parent_chunk = self._parent_lookup[parent_id]
                parent_context = parent_chunk.get("text", "")

            result["parent_context"] = parent_context
            result["has_parent_context"] = bool(parent_context)
            enriched.append(result)

        logger.info(
            "Parent context enrichment complete",
            extra=safe_extra(
                total=len(enriched),
                with_parent=sum(
                    1 for r in enriched if r["has_parent_context"]
                ),
            )
        )
        return enriched

    def _empty_result(self, query: str, reason: str) -> dict:
        """Return empty result structure."""
        logger.warning(
            "Empty retrieval result",
            extra=safe_extra(query_preview=query[:50], reason=reason)
        )
        return {
            "results": [],
            "mode": reason,
            "bm25_count": 0,
            "vector_count": 0,
            "total_before_fusion": 0,
            "query": query,
            "filters": None,
        }

    def update_parent_lookup(self, parent_lookup: dict) -> None:
        """Update parent lookup (after new documents indexed)."""
        self._parent_lookup.update(parent_lookup)
        logger.info(
            "Parent lookup updated",
            extra=safe_extra(total_parents=len(self._parent_lookup))
        )

    def set_bm25(self, bm25_handler) -> None:
        """Update BM25 handler."""
        self._bm25 = bm25_handler
        self._bm25_available = (
            bm25_handler is not None and bm25_handler.is_ready
        )

    def set_vector_store(self, vector_store) -> None:
        """Update vector store."""
        self._vector_store = vector_store
        self._vector_available = vector_store is not None

    @property
    def retrieval_mode_available(self) -> str:
        """What retrieval modes are currently available."""
        if self._vector_available and self._bm25_available:
            return "hybrid"
        elif self._vector_available:
            return "vector_only"
        elif self._bm25_available:
            return "bm25_only"
        return "none"
    
