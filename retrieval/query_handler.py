"""
retrieval/query_handler.py

PURPOSE:
    Handle complex queries that need decomposition.
    Rule-based decomposition first — LLM only if needed.

DESIGN:
    Simple query → pass through directly
    Comparison query → decompose into 2 sub-queries
    Multi-part query → decompose into N sub-queries
    Each sub-query → retrieve independently → merge results

FALLBACK:
    Rule-based decomp fails → try Ollama
    Ollama fails → use original query as-is (no decomp)
    This ensures we always retrieve something

USAGE:
    from retrieval.query_handler import QueryHandler
    handler = QueryHandler(retriever, classifier)
    result = handler.handle("Compare 2022 vs 2023 revenue", top_k=5)
"""

from __future__ import annotations

import re
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.fallback_manager import try_with_fallback
from retrieval.query_classifier import QueryClassifier, QueryClassification
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# RULE-BASED DECOMPOSER
# ---------------------------------------------------------------------------

def decompose_comparison_query(query: str, classification: QueryClassification) -> list[str]:
    """
    Decompose a comparison query into sub-queries.

    Example:
        "Compare revenue in 2022 vs 2023"
        → ["What was revenue in 2022?",
           "What was revenue in 2023?"]

    Args:
        query: Original query
        classification: Classification result with years/companies

    Returns:
        List of sub-query strings
    """
    sub_queries = []
    years = classification.detected_years
    companies = classification.detected_companies
    metrics = classification.detected_metrics

    metric_str = " and ".join(metrics[:2]) if metrics else "financial performance"

    # Year-based comparison
    if len(years) >= 2:
        for year in years[:3]:  # max 3 years
            sub_queries.append(
                f"What was {metric_str} in {year}?"
            )
        return sub_queries

    # Company-based comparison
    if len(companies) >= 2:
        for company in companies[:2]:
            sub_queries.append(
                f"What was {company} {metric_str}?"
            )
        return sub_queries

    # Year-over-year without explicit years
    if any(
        phrase in query.lower()
        for phrase in ["year over year", "yoy", "previous year",
                       "prior year", "last year"]
    ):
        sub_queries = [
            f"What was {metric_str} in the most recent fiscal year?",
            f"What was {metric_str} in the prior fiscal year?",
        ]
        return sub_queries

    # Fallback: return original as single query
    return [query]


def decompose_multi_part_query(query: str) -> list[str]:
    """
    Split a multi-part query into individual questions.

    Example:
        "What was revenue and what were the risk factors?"
        → ["What was revenue?", "What were the risk factors?"]

    Args:
        query: Original multi-part query

    Returns:
        List of sub-query strings
    """
    # Split on "and what", "and how", "also", etc.
    split_patterns = [
        r"\s+and\s+what\s+",
        r"\s+and\s+how\s+",
        r"\s+and\s+why\s+",
        r"\s+also\s+",
        r";\s*",
        r"\?\s+",
    ]

    parts = [query]
    for pattern in split_patterns:
        new_parts = []
        for part in parts:
            split = re.split(pattern, part, flags=re.IGNORECASE)
            new_parts.extend(split)
        parts = new_parts

    # Clean and filter parts
    sub_queries = []
    for part in parts:
        part = part.strip().strip("?").strip()
        if len(part) > 10:
            # Ensure it ends with ?
            if not part.endswith("?"):
                part += "?"
            sub_queries.append(part)

    return sub_queries if len(sub_queries) > 1 else [query]


# ---------------------------------------------------------------------------
# QUERY HANDLER
# ---------------------------------------------------------------------------

class QueryHandler:
    """
    Handles query classification + decomposition + retrieval.

    For simple queries → direct retrieval
    For complex queries → decompose → retrieve each → merge

    Usage:
        handler = QueryHandler(
            retriever=hybrid_retriever,
            classifier=QueryClassifier(),
        )
        result = handler.handle("Compare 2022 vs 2023 revenue")
    """

    def __init__(
        self,
        retriever,
        classifier: Optional[QueryClassifier] = None,
    ):
        self._retriever = retriever
        self._classifier = classifier or QueryClassifier()
        logger.info("QueryHandler initialized")

    def handle(
        self,
        query: str,
        top_k: int = config.RERANK_TOP_K,
        filters: Optional[dict] = None,
    ) -> dict:
        """
        Handle a query end-to-end.
        Classifies, decomposes if needed, retrieves, merges.

        Args:
            query: User query string
            top_k: Final number of chunks to return
            filters: Optional metadata filters

        Returns:
            Dict with:
                results: final ranked chunks
                classification: QueryClassification object
                sub_queries: list of sub-queries used
                retrieval_mode: how retrieval was done
                query: original query
        """
        with log_latency(logger, f"query_handle"):

            # Step 1: Classify
            classification = self._classifier.classify(query)

            logger.info(
                "Handling query",
                extra=safe_extra(
                    query_type=classification.query_type,
                    needs_decomp=classification.needs_decomp,
                    query_preview=query[:60],
                )
            )

            # Step 2: Decompose if needed
            if classification.needs_decomp:
                sub_queries = self._decompose(query, classification)
            else:
                sub_queries = [query]

            # Step 3: Retrieve for each sub-query
            all_results = []
            retrieval_modes = []

            for sq in sub_queries:
                ret = self._retriever.retrieve(
                    query=sq,
                    top_k=config.RETRIEVAL_TOP_K,
                    filters=filters,
                    fetch_parents=True,
                )
                all_results.extend(ret.get("results", []))
                retrieval_modes.append(ret.get("mode", "unknown"))

            # Step 4: Deduplicate and rank
            from retrieval.hybrid_retriever import deduplicate_results
            all_results = deduplicate_results(all_results)

            # Re-sort by score after merge
            all_results.sort(key=lambda x: x.get("score", 0), reverse=True)

            # Trim to top_k
            final_results = all_results[:top_k]

            logger.info(
                "Query handling complete",
                extra=safe_extra(
                    sub_queries=len(sub_queries),
                    total_retrieved=len(all_results),
                    final_count=len(final_results),
                    modes=retrieval_modes,
                )
            )

        return {
            "results": final_results,
            "classification": classification,
            "sub_queries": sub_queries,
            "retrieval_modes": retrieval_modes,
            "query": query,
            "filters": filters,
        }

    def _decompose(
        self,
        query: str,
        classification: QueryClassification,
    ) -> list[str]:
        """
        Decompose query using rule-based logic with Ollama fallback.

        Fallback chain:
        1. Rule-based decomposition
        2. Ollama LLM decomposition
        3. Return original query (no decomposition)
        """
        sub_queries, method = try_with_fallback(
            chain_name="QueryDecomposer",
            providers=[
                ("RuleBased",
                 lambda: self._rule_based_decompose(query, classification)),
                ("OllamaDecomp",
                 lambda: self._llm_decompose(query, classification)),
            ],
            default=[query],
            quality_impact=(
                "Query decomposition failed — using original query. "
                "Complex queries may have lower retrieval quality."
            )
        )

        if len(sub_queries) == 1 and sub_queries[0] == query:
            logger.info(
                "No decomposition applied — using original query",
                extra=safe_extra(method=method)
            )
        else:
            logger.info(
                "Query decomposed",
                extra=safe_extra(
                    method=method,
                    sub_count=len(sub_queries),
                    sub_queries=sub_queries,
                )
            )

        return sub_queries

    def _rule_based_decompose(
        self,
        query: str,
        classification: QueryClassification,
    ) -> list[str]:
        """Apply rule-based decomposition."""
        if classification.query_type == "comparison":
            result = decompose_comparison_query(query, classification)
        elif classification.query_type == "multi_part":
            result = decompose_multi_part_query(query)
        else:
            result = [query]

        if not result or len(result) == 0:
            raise ValueError("Rule-based decomposition returned empty")

        return result

    def _llm_decompose(
        self,
        query: str,
        classification: QueryClassification,
    ) -> list[str]:
        """
        Use local Ollama to decompose complex query.
        Only called if rule-based fails.
        """
        from config import config
        import requests

        prompt = f"""Break this financial query into 2-3 simpler sub-queries.
Return ONLY the sub-queries, one per line, no numbering.

Query: {query}

Sub-queries:"""

        models_to_try = [
            config.OLLAMA_MODEL_PRIMARY,
            config.OLLAMA_MODEL_FALLBACK1,
        ]

        for model in models_to_try:
            try:
                response = requests.post(
                    f"{config.OLLAMA_BASE_URL}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0, "num_predict": 150},
                    },
                    timeout=15,
                )
                if response.status_code == 200:
                    text = response.json().get("response", "")
                    lines = [
                        l.strip() for l in text.strip().split("\n")
                        if l.strip() and len(l.strip()) > 5
                    ]
                    if len(lines) >= 2:
                        logger.info(
                            "LLM decomposition successful",
                            extra=safe_extra(
                                model=model,
                                sub_count=len(lines),
                            )
                        )
                        return lines[:3]

            except Exception as e:
                logger.warning(
                    f"Ollama decomposition failed for {model}",
                    extra=safe_extra(error=str(e))
                )
                continue

        raise RuntimeError("LLM decomposition failed for all models")
    
